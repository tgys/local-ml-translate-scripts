{
  description = "OPUS-MT translation server using IREE (AMD AIE / CPU)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };

        python = pkgs.python3;

        # Build optimum-onnx from PyPI (still needed for ONNX export step)
        optimum-onnx = python.pkgs.buildPythonPackage rec {
          pname = "optimum-onnx";
          version = "0.1.0";
          format = "wheel";
          src = pkgs.fetchurl {
            url = "https://files.pythonhosted.org/packages/41/89/4be9d226bc74fd0eb405d1efea62e86d6f0f31841dae9c5898ee12eb482f/optimum_onnx-0.1.0-py3-none-any.whl";
            hash = "sha256-AwHsem7Fx3pXWB6ZcNOAptwQS9uPFbKC4Fr0DYKcLto=";
          };
          dependencies = with python.pkgs; [
            optimum
            onnx
            onnxruntime
            transformers
          ];
          pythonRelaxDeps = [ "optimum" "transformers" ];
          nativeBuildInputs = [ python.pkgs.pythonRelaxDepsHook ];
          dontBuild = true;
          doCheck = false;
        };

        # Export env: needs PyTorch for the one-time ONNX conversion
        exportPythonEnv = python.withPackages (ps: [
          optimum-onnx
          ps.optimum
          ps.onnxruntime
          ps.onnx
          ps.transformers
          ps.sentencepiece
          ps.torch
        ]);

        venvDir = "~/.local/share/iree-translate-venv";
        onnxDir = "~/.local/share/opus-mt-onnx";
        vmfbDir = "~/.local/share/opus-mt-iree";

        glibcPkg = pkgs.glibc;
        libPath = pkgs.lib.makeLibraryPath [
          pkgs.stdenv.cc.cc.lib
          pkgs.zlib
          glibcPkg
        ];

        # Bash snippet: ensure the IREE venv exists with all deps
        ensure-venv = ''
          VENV=$(eval echo "${venvDir}")
          export LD_LIBRARY_PATH="${libPath}:''${LD_LIBRARY_PATH:-}"
          if ! "$VENV/bin/python" -c "import iree.runtime" 2>/dev/null; then
            echo "Setting up IREE venv at $VENV..." >&2
            ${python}/bin/python3 -m venv "$VENV"
            "$VENV/bin/pip" install -q --upgrade pip >&2
            "$VENV/bin/pip" install -q \
              iree-base-compiler \
              iree-base-runtime \
              onnx \
              transformers \
              sentencepiece \
              numpy \
              protobuf >&2
            # Try AMD AIE plugin (may not be on PyPI — install from
            # https://github.com/nod-ai/iree-amd-aie/releases if needed)
            "$VENV/bin/pip" install -q iree-amd-aie 2>/dev/null || \
              echo "Note: iree-amd-aie pip package not found. AMD AIE" \
                   "compilation requires manual install from nod-ai releases." >&2
            # Patch all IREE ELF binaries + shared libs for NixOS
            IREE_LIBS="$VENV/lib/python3.*/site-packages/iree/compiler/_mlir_libs"
            IREE_LIBS=$(echo $IREE_LIBS)
            if [ -d "$IREE_LIBS" ]; then
              for bin in "$IREE_LIBS"/iree-*; do
                [ -f "$bin" ] && ${pkgs.file}/bin/file "$bin" | grep -q "ELF.*executable" && \
                  ${pkgs.patchelf}/bin/patchelf \
                    --set-interpreter "${glibcPkg}/lib/ld-linux-x86-64.so.2" \
                    --set-rpath "$IREE_LIBS:${libPath}" "$bin" 2>/dev/null
              done
              for lib in "$IREE_LIBS"/*.so*; do
                [ -f "$lib" ] && ! [ -L "$lib" ] && ${pkgs.patchelf}/bin/patchelf \
                  --set-rpath "$IREE_LIBS:${libPath}" "$lib" 2>/dev/null
              done
            fi
            echo "IREE venv ready." >&2
          fi
        '';

        # The server Python code, written as a separate file to avoid
        # heredoc / Nix escaping issues.
        serverPy = pkgs.writeText "translate-server.py" ''
          import socket
          import select
          import os
          import sys
          import json
          import numpy as np
          from pathlib import Path

          SOCKET_PATH = os.environ.get("TRANSLATE_SOCKET", "/tmp/translate.sock")
          ONNX_DIR = Path(os.path.expanduser("${onnxDir}"))
          VMFB_DIR = Path(os.path.expanduser("${vmfbDir}"))


          def main():
              import iree.runtime as ireert
              from transformers import MarianTokenizer

              # Read model / generation configs from the ONNX dir
              with open(ONNX_DIR / "config.json") as f:
                  config = json.load(f)
              with open(ONNX_DIR / "generation_config.json") as f:
                  gen_config = json.load(f)

              decoder_start_token_id = config["decoder_start_token_id"]
              eos_token_id = gen_config["eos_token_id"]
              forced_eos_token_id = gen_config.get("forced_eos_token_id", eos_token_id)
              bad_words_ids = gen_config.get("bad_words_ids", [])
              max_length = gen_config.get("max_length", 512)

              # Determine which backend was used for compilation
              backend_file = VMFB_DIR / "backend"
              if backend_file.exists():
                  backend = backend_file.read_text().strip()
              else:
                  backend = "llvm-cpu"

              encoder_vmfb = VMFB_DIR / "encoder_model.vmfb"
              decoder_vmfb = VMFB_DIR / "decoder_model.vmfb"

              if not encoder_vmfb.exists() or not decoder_vmfb.exists():
                  print(
                      f"Error: compiled IREE models not found at {VMFB_DIR}\n"
                      "Run compile-iree-models first.",
                      file=sys.stderr, flush=True,
                  )
                  sys.exit(1)

              # Pick the IREE runtime driver that matches the compiled backend
              driver = "xrt" if backend == "amd-aie" else "local-task"
              try:
                  _ = ireert.Config(driver)
              except Exception:
                  print(f"Driver {driver!r} unavailable, falling back to local-task",
                        flush=True)
                  driver = "local-task"
              print(f"IREE driver: {driver}  (compiled backend: {backend})", flush=True)

              # Load encoder
              print("Loading encoder...", flush=True)
              enc_config = ireert.Config(driver)
              enc_ctx = ireert.SystemContext(config=enc_config)
              enc_mod = ireert.VmModule.mmap(enc_ctx.instance, str(encoder_vmfb))
              enc_ctx.add_vm_module(enc_mod)

              # Load decoder
              print("Loading decoder...", flush=True)
              dec_config = ireert.Config(driver)
              dec_ctx = ireert.SystemContext(config=dec_config)
              dec_mod = ireert.VmModule.mmap(dec_ctx.instance, str(decoder_vmfb))
              dec_ctx.add_vm_module(dec_mod)

              tokenizer = MarianTokenizer.from_pretrained(str(ONNX_DIR))
              print("Models loaded — ready for translations.", flush=True)

              # Resolve entry-point names (ONNX import may use "main_graph" or "main")
              def _find_entry(ctx_modules):
                  mod = ctx_modules.module
                  for name in ("main_graph", "main"):
                      fn = getattr(mod, name, None)
                      if fn is not None:
                          return fn
                  raise RuntimeError(
                      "Could not find entry-point function in IREE module"
                  )

              enc_fn = _find_entry(enc_ctx.modules)
              dec_fn = _find_entry(dec_ctx.modules)

              # ---- socket server (same interface as the old ONNX version) ----
              if os.path.exists(SOCKET_PATH):
                  os.remove(SOCKET_PATH)

              server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
              server.bind(SOCKET_PATH)
              os.chmod(SOCKET_PATH, 0o600)
              server.listen(5)

              def translate(text):
                  inputs = tokenizer(text, return_tensors="np", padding=True)
                  input_ids = inputs["input_ids"].astype(np.int64)
                  attention_mask = inputs["attention_mask"].astype(np.int64)

                  # Encoder forward pass  (inputs: input_ids, attention_mask)
                  encoder_out = enc_fn(input_ids, attention_mask)
                  encoder_hidden = np.asarray(encoder_out)

                  # Greedy autoregressive decode
                  # Decoder ONNX input order: encoder_attention_mask, input_ids,
                  # encoder_hidden_states.  Returns (logits, *kv_cache).
                  dec_ids = np.array([[decoder_start_token_id]], dtype=np.int64)
                  for _ in range(max_length):
                      dec_out = dec_fn(attention_mask, dec_ids, encoder_hidden)
                      # First output is logits; rest are KV-cache (ignored)
                      logits_np = np.asarray(
                          dec_out[0] if isinstance(dec_out, (list, tuple))
                          else dec_out
                      )
                      next_logits = logits_np[0, -1, :].copy()

                      # Suppress bad-words
                      for bw in bad_words_ids:
                          if len(bw) == 1:
                              next_logits[bw[0]] = -float("inf")

                      next_token = int(np.argmax(next_logits))
                      if next_token == eos_token_id:
                          break
                      dec_ids = np.concatenate(
                          [dec_ids, np.array([[next_token]], dtype=np.int64)],
                          axis=-1,
                      )

                  # Append forced EOS if configured
                  if forced_eos_token_id is not None:
                      dec_ids = np.concatenate(
                          [dec_ids, np.array([[forced_eos_token_id]], dtype=np.int64)],
                          axis=-1,
                      )

                  return tokenizer.decode(dec_ids[0], skip_special_tokens=True)

              # Main accept loop
              while True:
                  try:
                      conn, _ = server.accept()
                      text = conn.recv(4096).decode().strip()
                      if not text:
                          conn.close()
                          continue

                      # Drain queued connections — fzf fires a new preview
                      # on every keystroke, so only the latest matters.
                      while True:
                          readable, _, _ = select.select([server], [], [], 0)
                          if not readable:
                              break
                          conn.close()
                          conn, _ = server.accept()
                          text = conn.recv(4096).decode().strip()
                          if not text:
                              conn.close()
                              continue

                      result = translate(text)
                      conn.send(result.encode())
                      conn.close()
                  except Exception as e:
                      print(f"Error: {e}", file=sys.stderr, flush=True)

          if __name__ == "__main__":
              main()
        '';
      in
      {
        packages = {
          # One-time: export PyTorch model to ONNX (source format for IREE)
          export-model = pkgs.writeScriptBin "export-opus-mt-onnx" ''
            #!${exportPythonEnv}/bin/python3
            """One-shot export of Opus-MT model to ONNX format."""
            import os, sys
            from pathlib import Path
            from optimum.exporters.onnx import main_export

            MODEL = os.environ.get("TRANSLATE_MODEL", "Helsinki-NLP/opus-mt-tc-big-it-en")
            OUTPUT = Path(os.path.expanduser("${onnxDir}"))

            if OUTPUT.exists() and any(OUTPUT.glob("*.onnx")):
                print(f"ONNX model already exists at {OUTPUT}", flush=True)
                print("Delete the directory to re-export.", flush=True)
                sys.exit(0)

            OUTPUT.mkdir(parents=True, exist_ok=True)
            print(f"Exporting {MODEL} to ONNX at {OUTPUT}...", flush=True)
            main_export(MODEL, output=OUTPUT, task="text2text-generation-with-past")
            print("Export complete.", flush=True)
          '';

          # Set up the IREE Python venv
          setup-venv = pkgs.writeShellScriptBin "setup-iree-venv" ''
            ${ensure-venv}
            echo "IREE venv ready at $VENV"
          '';

          # Compile ONNX models → IREE VMFB (default: try amd-aie, fallback llvm-cpu)
          compile-models = pkgs.writeShellScriptBin "compile-iree-models" ''
            set -euo pipefail
            ${ensure-venv}
            ONNX=$(eval echo "${onnxDir}")
            VMFB=$(eval echo "${vmfbDir}")
            export PATH="$VENV/bin:$PATH"

            mkdir -p "$VMFB"

            BACKEND="''${1:-amd-aie}"
            echo "Target backend: $BACKEND"

            compile_model() {
              local model="$1"
              local backend="$2"

              if [ -f "$VMFB/$model.vmfb" ]; then
                echo "$model.vmfb already exists, skipping (delete to recompile)"
                return 0
              fi

              echo "==> Importing $model.onnx to MLIR..."
              iree-import-onnx "$ONNX/$model.onnx" -o "$VMFB/$model.mlir"

              echo "==> Compiling $model for $backend..."
              local extra_flags=""
              if [ "$backend" = "amd-aie" ]; then
                extra_flags="--iree-amdaie-target-device=npu1_4col"
              fi

              if iree-compile "$VMFB/$model.mlir" \
                  --iree-hal-target-backends="$backend" \
                  $extra_flags \
                  -o "$VMFB/$model.vmfb" 2>&1; then
                echo "    $model compiled for $backend."
              else
                echo "    $backend compilation failed for $model."
                if [ "$backend" != "llvm-cpu" ]; then
                  echo "    Falling back to llvm-cpu..."
                  iree-compile "$VMFB/$model.mlir" \
                    --iree-hal-target-backends=llvm-cpu \
                    -o "$VMFB/$model.vmfb"
                  backend="llvm-cpu"
                  echo "    $model compiled for llvm-cpu (fallback)."
                else
                  rm -f "$VMFB/$model.mlir"
                  return 1
                fi
              fi

              rm -f "$VMFB/$model.mlir"
              # Record which backend actually succeeded
              echo "$backend" > "$VMFB/backend"
            }

            for model in encoder_model decoder_model; do
              compile_model "$model" "$BACKEND"
            done

            echo ""
            echo "Done. Models at $VMFB  (backend: $(cat "$VMFB/backend"))"
          '';

          # Translation server using IREE runtime
          translate-server = pkgs.writeShellScriptBin "translate-server" ''
            ${ensure-venv}
            export PATH="$VENV/bin:$PATH"
            exec "$VENV/bin/python" ${serverPy}
          '';

          # Quick CLI translate (unchanged)
          translate = pkgs.writeShellScriptBin "translate" ''
            echo "$*" | ${pkgs.socat}/bin/socat -t5 - UNIX-CONNECT:"''${XDG_RUNTIME_DIR}/translate.sock"
          '';

          default = self.packages.${system}.translate-server;
        };
      }
    );
}
