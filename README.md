# Final-OCR — Smart Text Reader

**Text Reader for Blind People** — Python OCR application with step-by-step preprocessing, text detection, and recognition. Built for a Master 2 dissertation in Telecommunications Engineering (*assistive text reading for visually impaired users*).

**Repository:** [daliawail66-lang/Final-OCR](https://github.com/daliawail66-lang/Final-OCR)

## Description

Final-OCR is a desktop OCR system that combines **OpenCV** preprocessing, **Tesseract** text detection/recognition, and a **customtkinter** GUI. Users can upload or drag-and-drop images, apply each preprocessing stage independently (grayscale → noise reduction → thresholding), inspect results for dissertation figures, then run detection and full-page recognition on real-world photos such as signs and billboards.

## Quick start

### 1. Install Tesseract OCR

Download from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki). On Windows, install to:

`C:\Program Files\Tesseract-OCR\`

The app auto-detects this path. Install language packs (English, French, Arabic) during setup if needed.

### 2. Install Python dependencies

```powershell
cd OCR
pip install -r requirements.txt
```

### 3. Run the application

```powershell
python main.py
```

## GUI workflow

1. **Upload Image** or **drag & drop** onto the preview
2. View **Original → Grayscale → Noise Reduction → Thresholding** (each step runs independently)
3. **Show Processing Steps** — side-by-side comparison for dissertation screenshots
4. **Text Detection** — green bounding boxes on detected words
5. **Text Recognition** / **Full Pipeline** — extracted text in the right panel
6. **Save Text** — export to `.txt`

## Project structure

```
OCR/
├── main.py              # Entry point
├── requirements.txt
├── README.md            # Detailed documentation
└── src/
    ├── preprocessing.py # Grayscale, denoise, threshold
    ├── detection.py     # Tesseract layout analysis
    ├── recognition.py   # LSTM full-page OCR
    └── gui.py           # Resizable customtkinter UI
```

## Requirements

- Python 3.10+
- Tesseract OCR 5.x
- Windows (drag-and-drop); Linux/macOS supported except drag-and-drop

## License

Academic work — free for educational and non-commercial use.
