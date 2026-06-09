# Smart Text Reader — OCR System

**GitHub:** [daliawail66-lang/Final-OCR](https://github.com/daliawail66-lang/Final-OCR)

OCR prototype for a Master 2 dissertation: *A text reader for visually impaired users*. Implements a full **preprocessing → detection → recognition** pipeline using OpenCV and Tesseract, with a professional graphical interface designed for dissertation screenshots (Figures 3.1–3.7).

## Features

### Preprocessing (independent steps)

- **Grayscale Conversion** — single-channel luminance image
- **Noise Reduction** — median-filter denoising
- **Thresholding** — adaptive binarization for visualization
- **Show Processing Steps** — Original → Grayscale → Noise Reduction → Thresholding in one window
- **Preprocess All** — run all three steps at once

### OCR pipeline

- **Text Detection** — Tesseract layout analysis with bounding boxes and confidence scores
- **Text Recognition** — full-page LSTM OCR on grayscale (sparse-text mode for photos/signs)
- **Full Pipeline** — preprocess, detect, and recognize in one click

### GUI

- Dark-mode **customtkinter** interface
- **Upload** or **drag-and-drop** image loading
- **Resizable** window and live image preview
- View tabs: Original, Grayscale, Noise Reduced, Thresholded, Detection
- Live metrics: regions detected, mean confidence, processing time
- Languages: `eng`, `fra`, `ara`, `eng+fra`

## Project structure

```
OCR/
├── main.py
├── requirements.txt
└── src/
    ├── preprocessing.py   # grayscale_conversion, noise_reduction, thresholding
    ├── detection.py       # TextRegion, detect_text_regions, draw_bounding_boxes
    ├── recognition.py     # recognize_full_image, recognize_regions
    └── gui.py             # OCRApp, ProcessingStepsWindow, launch_gui
```

## Installation

### Tesseract OCR

- **Windows**: [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) → `C:\Program Files\Tesseract-OCR\`
- **Linux**: `sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara`
- **macOS**: `brew install tesseract`

### Python packages

```bash
pip install -r requirements.txt
```

Dependencies: `opencv-python`, `pytesseract`, `Pillow`, `numpy`, `customtkinter`, `windnd` (Windows drag-and-drop).

## Usage

```bash
python main.py
```

### Dissertation screenshot guide

| Figure | How to capture |
|--------|----------------|
| 3.1 GUI Interface | Full application window |
| 3.2 Original Image | Upload image → **Original** tab |
| 3.3 Grayscale | **Grayscale** button → **Grayscale** tab |
| 3.4 Noise Reduction | **Noise Reduction** button → **Noise Reduced** tab |
| 3.5 Thresholding | **Thresholding** button → **Thresholded** tab |
| 3.6 Text Detection | **Text Detection** → **Detection** tab |
| 3.7 OCR Output | **Text Recognition** or **Full Pipeline** → right panel |

## Technical notes

- **Recognition** uses the **grayscale** image (not the binary threshold map) for best LSTM accuracy on photos.
- **Detection** applies CLAHE enhancement and OCR-friendly resizing before calling Tesseract.
- **PSM 11** (sparse text) is used for scene photos, billboards, and signs.

## License

Academic work — free for educational and non-commercial use.
