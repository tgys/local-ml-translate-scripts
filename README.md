### Translation and OCR Tools

This directory contains two main tools:
1. **Popup Translator** - translation with live preview
2. **Screenshot OCR** - extracts text from screenshots

#### Popup Translator

this is a local translation system using OPUS-MT models with marianNMT and python, compiled to run via IREE.

##### Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        User Interface Layer                         │
├──────────────────┬──────────────────┬───────────────────────────────┤
│  translate-popup │  translate-region│     translate-toggle          │
│  (fzf live UI)   │  (OCR + overlay) │     (toggle overlay)          │
└────────┬─────────┴────────┬─────────┴───────────────┬───────────────┘
         │                  │                         │
         │ socat            │ socat                   │ (state files)
         ▼                  ▼                         ▼
┌─────────────────────────────────────────────────────────────────────┐
│              Unix Socket: $XDG_RUNTIME_DIR/translate.sock           │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      translate-server (Python)                      │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐  │
│  │ MarianTokenizer │  │  IREE Encoder   │  │   IREE Decoder      │  │
│  │ (HuggingFace)   │  │  (encoder.vmfb) │  │   (decoder.vmfb)    │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

#### Screenshot OCR

this is a shell script that uses the latest screenshots (fetched on a region with slurp) with tesseract

1. Finds latest PNG in `~/Pictures/screenshots/`
2. Preprocesses with ImageMagick:
   - Convert to grayscale (`-colorspace Gray`)
   - Sharpen (`-sharpen 0x1`)
   - Upscale 3x (`-resize 300%`) for better OCR accuracy
3. Runs Tesseract with:
   - OEM 1 (LSTM neural network engine)
   - PSM 3 (automatic page segmentation)
   - Languages: English + Italian
   - Custom tessdata from `~/.local/share/tessdata/`
4. Copies result to the clipboard
