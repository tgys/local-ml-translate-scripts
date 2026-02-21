{
  description = "Screenshot OCR - Extract text from screenshots with a keyboard shortcut";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
        pythonOcrEnv = pkgs.python3.withPackages (ps: with ps; [
          pynput
          paddleocr
          paddlepaddle
        ]);
      in
      {
        packages = {
          screenshot-ocr = pkgs.writeScriptBin "screenshot-ocr" ''
            #!${pythonOcrEnv}/bin/python3
            """
            Screenshot OCR - Extract text from screenshots with PaddleOCR.
            Default shortcut: Ctrl+Shift+O
            """

            import subprocess
            from pathlib import Path
            from pynput import keyboard
            from paddleocr import PaddleOCR

            SCREENSHOTS_DIR = Path.home() / "Pictures" / "screenshots"
            SHORTCUT = {keyboard.Key.ctrl, keyboard.Key.shift, keyboard.KeyCode.from_char('o')}

            current_keys = set()

            print("Loading PaddleOCR model...", flush=True)
            ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
            print("PaddleOCR model loaded.", flush=True)

            def get_latest_screenshot():
                extensions = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
                images = [f for f in SCREENSHOTS_DIR.iterdir() if f.suffix.lower() in extensions]
                if not images:
                    return None
                return max(images, key=lambda f: f.stat().st_mtime)

            def extract_text(image_path):
                result = ocr.ocr(str(image_path), cls=True)
                if not result or not result[0]:
                    return ""
                lines = [line[1][0] for line in result[0]]
                return "\n".join(lines)

            def copy_to_clipboard(text):
                try:
                    subprocess.run(['${pkgs.xclip}/bin/xclip', '-selection', 'clipboard'], input=text.encode(), check=True)
                    return True
                except FileNotFoundError:
                    return False

            def send_notification(title, message):
                try:
                    subprocess.run(['${pkgs.libnotify}/bin/notify-send', title, message[:200]], check=False)
                except FileNotFoundError:
                    pass

            def on_shortcut_triggered():
                screenshot = get_latest_screenshot()
                if not screenshot:
                    send_notification("Screenshot OCR", f"No screenshots found in {SCREENSHOTS_DIR}")
                    print(f"No screenshots found in {SCREENSHOTS_DIR}")
                    return

                print(f"Processing: {screenshot.name}")
                text = extract_text(screenshot)

                if text:
                    if copy_to_clipboard(text):
                        send_notification("Screenshot OCR", f"Copied to clipboard:\n{text[:100]}...")
                        print(f"Copied to clipboard:\n{text}")
                    else:
                        send_notification("Screenshot OCR", "Text extracted (clipboard unavailable)")
                        print(f"Extracted text:\n{text}")
                else:
                    send_notification("Screenshot OCR", "No text found in image")
                    print("No text found in image")

            def on_press(key):
                current_keys.add(key)
                if all(k in current_keys for k in SHORTCUT):
                    on_shortcut_triggered()

            def on_release(key):
                current_keys.discard(key)

            def main():
                print(f"Screenshot OCR running...")
                print(f"Screenshots folder: {SCREENSHOTS_DIR}")
                print(f"Press Ctrl+Shift+O to extract text from latest screenshot")
                print("Press Ctrl+C to exit\n")

                with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
                    listener.join()

            if __name__ == "__main__":
                main()
          '';

          default = self.packages.${system}.screenshot-ocr;
        };
      }
    );
}
