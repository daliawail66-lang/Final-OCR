"""
Graphical user interface for the OCR system.

Built with customtkinter for a modern, dark-mode look. The GUI exposes each
preprocessing step (grayscale, noise reduction, thresholding) as independent
buttons with live preview, plus the OCR stages (detect, recognize) — useful
both as a demonstration tool and as a screenshot source for the dissertation.
"""

from __future__ import annotations

import os
import threading
import time
from tkinter import filedialog, messagebox
from typing import Callable, List, Optional

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from .detection import (
    TextRegion,
    detect_text_regions,
    detection_stats,
    draw_bounding_boxes,
)
from .preprocessing import (
    grayscale_conversion,
    noise_reduction,
    thresholding,
)
from .recognition import (
    RecognitionResult,
    recognize_full_image,
    recognize_regions,
    results_to_text,
)


PREVIEW_MIN_W = 280
PREVIEW_MIN_H = 180
COMPARISON_W = 220
COMPARISON_H = 160
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DROP_HINT = "Drag & drop an image here\n(PNG, JPG, BMP, TIFF, WEBP)"
# Sparse-text mode suits photos, billboards, and signs (this app's main use case).
RECOGNITION_PSM = 11


class ProcessingStepsWindow(ctk.CTkToplevel):
    """Side-by-side comparison of all preprocessing stages (dissertation figures)."""

    def __init__(self, parent: "OCRApp") -> None:
        super().__init__(parent)
        self.title("Processing Steps — Original → Grayscale → Noise Reduction → Thresholding")
        self.geometry("1100x320")
        self.minsize(800, 280)
        self.resizable(True, True)

        ctk.CTkLabel(
            self,
            text="Preprocessing Pipeline Comparison",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(pady=(15, 10))

        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=10)
        self._thumb_refs: List[ctk.CTkImage] = []

        steps = [
            ("Original", parent.original_image),
            ("Grayscale", parent.grayscale_image),
            ("Noise Reduction", parent.noise_reduced_image),
            ("Thresholding", parent.thresholded_image),
        ]

        for idx, (label, image) in enumerate(steps):
            cell = ctk.CTkFrame(row, fg_color="#1a1a1a")
            cell.pack(side="left", expand=True, fill="both", padx=6)

            ctk.CTkLabel(
                cell,
                text=label,
                font=ctk.CTkFont(size=13, weight="bold"),
            ).pack(pady=(8, 4))

            thumb = parent._render_thumbnail(image, COMPARISON_W, COMPARISON_H)
            if thumb is not None:
                self._thumb_refs.append(thumb)
                parent._keep_image_ref(thumb)
                img_lbl = ctk.CTkLabel(cell, image=thumb, text="")
                img_lbl.pack(padx=8, pady=4)
                img_lbl.image = thumb
            else:
                ctk.CTkLabel(
                    cell,
                    text="Not applied",
                    width=COMPARISON_W,
                    height=COMPARISON_H,
                    fg_color="#2a2a2a",
                    text_color="gray60",
                ).pack(padx=8, pady=4)

            if idx < len(steps) - 1:
                ctk.CTkLabel(
                    row,
                    text="→",
                    font=ctk.CTkFont(size=22, weight="bold"),
                    text_color="gray50",
                ).pack(side="left", padx=2)


class OCRApp(ctk.CTk):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Smart Text Reader - OCR System (Master 2 Dissertation)")
        self.geometry("1280x820")
        self.minsize(900, 560)

        self._preview_size = (640, 360)
        self._steps_window: Optional[ProcessingStepsWindow] = None

        self.original_image: Optional[np.ndarray] = None
        self.grayscale_image: Optional[np.ndarray] = None
        self.noise_reduced_image: Optional[np.ndarray] = None
        self.thresholded_image: Optional[np.ndarray] = None
        self.preprocessed_image: Optional[np.ndarray] = None
        self.displayed_image: Optional[np.ndarray] = None
        self.current_stage: str = "None"
        self.regions: List[TextRegion] = []
        self.results: List[RecognitionResult] = []
        self.current_image_path: Optional[str] = None
        self._ctk_image: Optional[ctk.CTkImage] = None
        self._image_refs: List[ctk.CTkImage] = []
        self._placeholder_ctk: Optional[ctk.CTkImage] = None
        self._busy = False
        self._pipeline_buttons: List[ctk.CTkButton] = []
        self._drag_drop_available = False
        self._dropped_files: Optional[list] = None

        self._build_ui()
        self._init_placeholder_image()
        self._setup_drag_drop()
        self._set_status("Ready. Upload or drag & drop an image to begin.")

    # --------------------------------------------------------------
    # UI construction
    # --------------------------------------------------------------
    def _build_ui(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=20, pady=(15, 5))

        ctk.CTkLabel(
            header,
            text="Smart Text Reader",
            font=ctk.CTkFont(size=24, weight="bold"),
        ).pack(side="left")

        ctk.CTkLabel(
            header,
            text="OCR System Simulation  |  Detection + Recognition",
            font=ctk.CTkFont(size=13),
            text_color="gray70",
        ).pack(side="left", padx=15)

        content = ctk.CTkFrame(self)
        content.pack(fill="both", expand=True, padx=20, pady=10)
        content.grid_columnconfigure(0, weight=3)
        content.grid_columnconfigure(1, weight=2)
        content.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(content)
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        self._build_left_panel(left)

        right = ctk.CTkFrame(content)
        right.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)
        self._build_right_panel(right)

        self.status = ctk.CTkLabel(
            self,
            text="Ready",
            anchor="w",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
        )
        self.status.pack(fill="x", padx=20, pady=(0, 10))

    def _build_left_panel(self, parent: ctk.CTkFrame) -> None:
        # --- Upload image (always visible at top) ---
        upload_section = ctk.CTkFrame(parent, fg_color="transparent")
        upload_section.pack(fill="x", padx=15, pady=(12, 8))

        ctk.CTkLabel(
            upload_section,
            text="1. Upload Image",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(fill="x")

        upload_btn = self._make_button(
            upload_section,
            "Upload Image",
            self.load_image,
            width=220,
            fg_color="#1f6aa5",
            hover_color="#155880",
        )
        upload_btn.pack(fill="x", pady=(6, 4))
        self._pipeline_buttons.append(upload_btn)

        self.file_label = ctk.CTkLabel(
            upload_section,
            text="No image selected — or drag & drop onto the preview",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
            anchor="w",
        )
        self.file_label.pack(fill="x")

        # --- Image preview ---
        ctk.CTkLabel(
            parent,
            text="Image Preview",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(pady=(8, 4))

        self.stage_label = ctk.CTkLabel(
            parent,
            text="Current stage: None",
            font=ctk.CTkFont(size=12),
            text_color="gray70",
        )
        self.stage_label.pack(pady=(0, 4))

        self.view_tabs = ctk.CTkSegmentedButton(
            parent,
            values=[
                "Original",
                "Grayscale",
                "Noise Reduced",
                "Thresholded",
                "Detection",
            ],
            command=self._on_view_change,
        )
        self.view_tabs.set("Original")
        self.view_tabs.pack(pady=4, padx=15, fill="x")

        self.image_frame = ctk.CTkFrame(parent, fg_color="#1a1a1a")
        self.image_frame.pack(fill="both", expand=True, padx=15, pady=8)
        self.image_frame.bind("<Configure>", self._on_preview_resize)

        self.image_label = ctk.CTkLabel(
            self.image_frame,
            text=DROP_HINT,
            fg_color="#1a1a1a",
            text_color="gray60",
            font=ctk.CTkFont(size=14),
        )
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")

        # --- Scrollable controls (preprocessing + OCR) ---
        controls = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        controls.pack(fill="x", padx=10, pady=(4, 12))

        # Preprocessing section
        ctk.CTkLabel(
            controls,
            text="2. Preprocessing",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=4, pady=(4, 2))

        ctk.CTkLabel(
            controls,
            text="Apply each step independently for dissertation screenshots",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
            anchor="w",
        ).pack(fill="x", padx=4, pady=(0, 6))

        preproc_row1 = ctk.CTkFrame(controls, fg_color="transparent")
        preproc_row1.pack(fill="x", pady=2)
        for text, cmd in [
            ("Grayscale", self.apply_grayscale),
            ("Noise Reduction", self.apply_noise_reduction),
            ("Thresholding", self.apply_thresholding),
        ]:
            btn = self._make_button(preproc_row1, text, cmd, width=145)
            btn.pack(side="left", padx=3, expand=True, fill="x")
            self._pipeline_buttons.append(btn)

        preproc_row2 = ctk.CTkFrame(controls, fg_color="transparent")
        preproc_row2.pack(fill="x", pady=(4, 10))

        show_steps_btn = self._make_button(
            preproc_row2,
            "Show Processing Steps",
            self.show_processing_steps,
            width=180,
            fg_color="#2b4a6e",
            hover_color="#1f3a56",
        )
        show_steps_btn.pack(side="left", padx=3, expand=True, fill="x")
        self._pipeline_buttons.append(show_steps_btn)

        preprocess_all_btn = self._make_button(
            preproc_row2,
            "Preprocess All",
            self.do_preprocess,
            width=140,
        )
        preprocess_all_btn.pack(side="left", padx=3, expand=True, fill="x")
        self._pipeline_buttons.append(preprocess_all_btn)

        # OCR pipeline section
        ctk.CTkLabel(
            controls,
            text="3. OCR Pipeline",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=4, pady=(6, 2))

        ctk.CTkLabel(
            controls,
            text="Run after preprocessing: detect text → recognize → or run everything at once",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
            anchor="w",
        ).pack(fill="x", padx=4, pady=(0, 6))

        ocr_row1 = ctk.CTkFrame(controls, fg_color="transparent")
        ocr_row1.pack(fill="x", pady=2)

        detect_btn = self._make_button(
            ocr_row1,
            "Text Detection",
            self.do_detect,
            width=160,
            fg_color="#7a5c1e",
            hover_color="#5c4516",
        )
        detect_btn.pack(side="left", padx=3, expand=True, fill="x")
        self._pipeline_buttons.append(detect_btn)

        recognize_btn = self._make_button(
            ocr_row1,
            "Text Recognition",
            self.do_recognize,
            width=160,
            fg_color="#5c3d7a",
            hover_color="#452d5c",
        )
        recognize_btn.pack(side="left", padx=3, expand=True, fill="x")
        self._pipeline_buttons.append(recognize_btn)

        full_pipeline_btn = self._make_button(
            controls,
            "Full Pipeline  (Preprocess → Detect → Recognize)",
            self.do_full_pipeline,
            width=400,
            fg_color="#1f8a3a",
            hover_color="#166b2c",
        )
        full_pipeline_btn.pack(fill="x", padx=3, pady=(6, 4))
        self._pipeline_buttons.append(full_pipeline_btn)

    def _build_right_panel(self, parent: ctk.CTkFrame) -> None:
        ctk.CTkLabel(
            parent,
            text="Recognized Text",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(pady=(15, 5))

        self.text_box = ctk.CTkTextbox(
            parent,
            font=ctk.CTkFont(family="Consolas", size=13),
            wrap="word",
        )
        self.text_box.pack(fill="both", expand=True, padx=15, pady=10)

        metrics_frame = ctk.CTkFrame(parent)
        metrics_frame.pack(fill="x", padx=15, pady=(0, 10))

        self.metric_regions = self._make_metric_row(
            metrics_frame, "Regions detected", "0"
        )
        self.metric_confidence = self._make_metric_row(
            metrics_frame, "Mean confidence", "0.0 %"
        )
        self.metric_time = self._make_metric_row(
            metrics_frame, "Processing time", "0 ms"
        )

        ctk.CTkLabel(
            parent,
            text="Language",
            font=ctk.CTkFont(size=12),
        ).pack(pady=(10, 0))

        self.lang_var = ctk.StringVar(value="eng")
        ctk.CTkOptionMenu(
            parent,
            variable=self.lang_var,
            values=["eng", "fra", "ara", "eng+fra"],
            width=150,
        ).pack(pady=5)

        actions = ctk.CTkFrame(parent, fg_color="transparent")
        actions.pack(fill="x", padx=15, pady=10)

        self._make_button(actions, "Save Text", self.save_text).pack(
            side="left", padx=4, expand=True, fill="x"
        )
        self._make_button(
            actions,
            "Clear",
            self.clear,
            fg_color="gray40",
            hover_color="gray30",
        ).pack(side="left", padx=4, expand=True, fill="x")

    def _make_button(
        self,
        parent,
        text: str,
        command,
        fg_color: Optional[str] = None,
        hover_color: Optional[str] = None,
        width: int = 120,
    ) -> ctk.CTkButton:
        kwargs = {"text": text, "command": command, "width": width, "height": 34}
        if fg_color:
            kwargs["fg_color"] = fg_color
        if hover_color:
            kwargs["hover_color"] = hover_color
        return ctk.CTkButton(parent, **kwargs)

    def _make_metric_row(
        self, parent: ctk.CTkFrame, label: str, initial: str
    ) -> ctk.CTkLabel:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=3)
        ctk.CTkLabel(
            row,
            text=label + ":",
            font=ctk.CTkFont(size=12),
            text_color="gray70",
            anchor="w",
        ).pack(side="left", padx=10)
        value = ctk.CTkLabel(
            row,
            text=initial,
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="e",
        )
        value.pack(side="right", padx=10)
        return value

    # --------------------------------------------------------------
    # Async helpers — keep the UI responsive during Tesseract calls
    # --------------------------------------------------------------
    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        for btn in self._pipeline_buttons:
            btn.configure(state=state)

    def _run_async(self, label: str, work: Callable[[], object], on_success) -> None:
        if self._busy:
            return

        self._set_busy(True)
        self._set_status(f"{label}…")

        def worker() -> None:
            try:
                result = work()
                self.after(0, lambda r=result: self._async_done(None, r, on_success))
            except Exception as exc:
                self.after(0, lambda e=exc: self._async_done(e, None, on_success))

        threading.Thread(target=worker, daemon=True).start()

    def _async_done(self, error: Optional[Exception], result, on_success) -> None:
        self._set_busy(False)
        if error is not None:
            messagebox.showerror(
                "OCR error",
                f"An error occurred:\n\n{error}",
            )
            self._set_status(f"Failed: {error}")
            return
        if result is None:
            messagebox.showerror(
                "OCR error",
                "The operation finished without a result. Please try again.",
            )
            self._set_status("Failed: empty result")
            return
        on_success(result)

    def _recognition_image(self) -> np.ndarray:
        """
        Grayscale image for Tesseract LSTM recognition.

        Binary threshold images are kept for dissertation screenshots only;
        they degrade recognition on real-world photos.
        """
        if self.noise_reduced_image is not None:
            return self.noise_reduced_image
        if self.grayscale_image is not None:
            return self.grayscale_image
        if self.original_image is None:
            raise ValueError("No image loaded.")
        return grayscale_conversion(self.original_image)

    def _detection_image(self) -> np.ndarray:
        """Grayscale image used to locate text regions."""
        return self._recognition_image()

    def _recognize_full_page(self, lang: str) -> str:
        """Run full-page OCR on the grayscale image (best quality output)."""
        return recognize_full_image(
            self._recognition_image(),
            lang=lang,
            psm=RECOGNITION_PSM,
        )

    def _ui_settings(self) -> dict:
        """Read Tk variables on the main thread before background OCR work."""
        return {"lang": self.lang_var.get()}

    def _recognize_text(
        self,
        prefer_full_page: bool = True,
        lang: Optional[str] = None,
    ) -> tuple[List[RecognitionResult], str]:
        """Run OCR logic (safe to call from a worker thread)."""
        if self.original_image is None:
            return [], ""
        if not self.regions:
            return [], ""

        if lang is None:
            lang = self.lang_var.get()

        rec_image = self._recognition_image()
        results = recognize_regions(rec_image, self.regions, lang=lang)
        text = results_to_text(results)

        if prefer_full_page:
            try:
                full = self._recognize_full_page(lang)
                if full.strip():
                    text = full
            except Exception:
                pass

        return results, (text or "").strip()

    def _apply_recognition_text(self, results: List[RecognitionResult], text: str) -> None:
        """Update the text panel on the main UI thread."""
        self.results = results
        self.text_box.delete("1.0", "end")
        self.text_box.insert(
            "1.0",
            text if text else "(no text recognized)",
        )

    # --------------------------------------------------------------
    # Actions
    # --------------------------------------------------------------
    def load_image(self) -> None:
        """Open a file dialog and load the selected image."""
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.load_image_from_path(path)

    def load_image_from_path(self, path: str) -> None:
        """Load an image from disk (used by Upload and drag-and-drop)."""
        if self._busy:
            self._set_status("Please wait — a step is already running.")
            return

        path = os.path.normpath(path)
        ext = os.path.splitext(path)[1].lower()
        if ext not in IMAGE_EXTENSIONS:
            messagebox.showwarning(
                "Unsupported file",
                f"Please drop a supported image file:\n{', '.join(sorted(IMAGE_EXTENSIONS))}",
            )
            return

        if not os.path.isfile(path):
            messagebox.showerror("Error", f"File not found:\n{path}")
            return

        try:
            image = self._read_image(path)
        except Exception as exc:
            messagebox.showerror("Error", f"Could not read image:\n{path}\n\n{exc}")
            return

        if image is None or image.size == 0:
            messagebox.showerror("Error", f"Could not read image:\n{path}")
            return

        self.current_image_path = path
        self.original_image = image
        self._reset_preprocessing_state()
        self.regions = []
        self.results = []
        self.text_box.delete("1.0", "end")
        self.view_tabs.set("Original")
        self.update_preview(self.original_image, "Original")
        self.file_label.configure(
            text=f"Loaded: {os.path.basename(path)}",
            text_color="gray80",
        )
        self.metric_regions.configure(text="0")
        self.metric_confidence.configure(text="0.0 %")
        self._set_status("Image Loaded — running preprocessing…")
        self._flash_drop_zone()
        self._auto_preprocess_and_show_steps()

    def _setup_drag_drop(self) -> None:
        """Enable drag-and-drop of image files onto the application window."""
        self.after_idle(self._install_drag_drop_hook)

    def _install_drag_drop_hook(self) -> None:
        """
        Register the Windows drop handler after the UI is ready.

        windnd fires from the Win32 message thread; we only stash paths here
        and process them on the Tk main loop to avoid Python 3.13 GIL crashes.
        """
        try:
            import windnd
        except ImportError:
            self._drag_drop_available = False
            return

        def on_drop(files) -> None:
            self._dropped_files = list(files)

        try:
            windnd.hook_dropfiles(self, func=on_drop)
            self._drag_drop_available = True
            self._poll_dropped_files()
        except Exception:
            self._drag_drop_available = False

    def _poll_dropped_files(self) -> None:
        """Process queued drag-and-drop paths on the Tk main thread."""
        pending = self._dropped_files
        if pending is not None:
            self._dropped_files = None
            self._handle_dropped_files(pending)
        if self.winfo_exists():
            self.after(150, self._poll_dropped_files)

    def _handle_dropped_files(self, files) -> None:
        """Load the first supported image from a drag-and-drop event."""
        if not files:
            return

        for raw in files:
            path = self._normalize_dropped_path(raw)
            ext = os.path.splitext(path)[1].lower()
            if ext in IMAGE_EXTENSIONS and os.path.isfile(path):
                self.load_image_from_path(path)
                return

        messagebox.showwarning(
            "Unsupported file",
            "Drop a single image file (PNG, JPG, BMP, TIFF, or WEBP).",
        )

    @staticmethod
    def _normalize_dropped_path(raw) -> str:
        """Convert a dropped path from windnd into a normal filesystem path."""
        if isinstance(raw, bytes):
            text = raw.decode("utf-8", errors="replace")
        else:
            text = str(raw)
        return os.path.normpath(text.strip().strip("{}").strip('"'))

    def _flash_drop_zone(self) -> None:
        """Brief visual feedback after a successful image drop or upload."""
        self.image_frame.configure(fg_color="#1f4a2e")
        self.after(180, lambda: self.image_frame.configure(fg_color="#1a1a1a"))

    def _auto_preprocess_and_show_steps(self) -> None:
        """Run all preprocessing steps after upload, then open the comparison view."""
        def work():
            gray = grayscale_conversion(self.original_image)
            denoised = noise_reduction(gray)
            binary = thresholding(denoised, method="adaptive")
            return gray, denoised, binary

        def done(payload):
            gray, denoised, binary = payload
            self.grayscale_image = gray
            self.noise_reduced_image = denoised
            self.thresholded_image = binary
            self.preprocessed_image = binary
            self.view_tabs.set("Original")
            self.update_preview(self.original_image, "Original")
            self._set_status("Image Loaded — preprocessing ready")
            self.show_processing_steps()

        self._run_async("Preprocessing", work, done)

    def apply_grayscale(self) -> None:
        """Apply grayscale conversion only and refresh the preview."""
        if not self._require_image():
            return

        self.grayscale_image = grayscale_conversion(self.original_image)
        self.noise_reduced_image = None
        self.thresholded_image = None
        self.preprocessed_image = None
        self.view_tabs.set("Grayscale")
        self.update_preview(self.grayscale_image, "Grayscale")
        self._set_status("Grayscale Applied")

    def apply_noise_reduction(self) -> None:
        """Apply median-filter noise reduction on the grayscale image."""
        if not self._require_image():
            return
        if self.grayscale_image is None:
            messagebox.showwarning(
                "Grayscale required",
                "Apply Grayscale Conversion first.",
            )
            return

        self.noise_reduced_image = noise_reduction(self.grayscale_image)
        self.thresholded_image = None
        self.preprocessed_image = None
        self.view_tabs.set("Noise Reduced")
        self.update_preview(self.noise_reduced_image, "Noise Reduction")
        self._set_status("Noise Reduction Applied")

    def apply_thresholding(self) -> None:
        """Apply binarization on the noise-reduced image."""
        if not self._require_image():
            return
        if self.noise_reduced_image is None:
            messagebox.showwarning(
                "Noise reduction required",
                "Apply Noise Reduction first.",
            )
            return

        self.thresholded_image = thresholding(
            self.noise_reduced_image, method="adaptive"
        )
        self.preprocessed_image = self.thresholded_image
        self.view_tabs.set("Thresholded")
        self.update_preview(self.thresholded_image, "Thresholding")
        self._set_status("Thresholding Applied")

    def show_processing_steps(self) -> None:
        """Open a comparison window with all preprocessing stages."""
        if self.original_image is None:
            messagebox.showwarning("No image", "Please load an image first.")
            return
        if (
            self._steps_window is not None
            and self._steps_window.winfo_exists()
        ):
            self._steps_window.destroy()
        self._steps_window = ProcessingStepsWindow(self)

    def update_preview(self, image: np.ndarray, stage: str) -> None:
        """Refresh the image preview and display the active processing stage."""
        self.current_stage = stage
        self.stage_label.configure(text=f"Current stage: {stage}")
        self._show_image(image)

    def _reset_preprocessing_state(self) -> None:
        """Clear all stored preprocessing results."""
        self.grayscale_image = None
        self.noise_reduced_image = None
        self.thresholded_image = None
        self.preprocessed_image = None
        self.current_stage = "None"
        self.stage_label.configure(text="Current stage: None")

    def do_preprocess(self) -> None:
        if not self._require_image():
            return

        t0 = time.perf_counter()
        def work_timed():
            gray = grayscale_conversion(self.original_image)
            denoised = noise_reduction(gray)
            binary = thresholding(denoised, method="adaptive")
            return gray, denoised, binary, (time.perf_counter() - t0) * 1000

        def done_timed(payload):
            gray, denoised, binary, dt = payload
            self.grayscale_image = gray
            self.noise_reduced_image = denoised
            self.thresholded_image = binary
            self.preprocessed_image = binary
            self.view_tabs.set("Thresholded")
            self.update_preview(binary, "Thresholding")
            self._update_time(dt)
            self._set_status(f"Thresholding Applied ({dt:.0f} ms)")

        self._run_async("Preprocessing", work_timed, done_timed)

    def do_detect(self) -> None:
        if not self._require_image():
            return

        lang = self._ui_settings()["lang"]
        t0 = time.perf_counter()

        def work():
            detect_image = self._detection_image()
            regions = detect_text_regions(
                detect_image,
                lang=lang,
                normalize=True,
            )
            results = recognize_regions(detect_image, regions, lang=lang)
            text = results_to_text(results)
            try:
                full = recognize_full_image(
                    self._recognition_image(),
                    lang=lang,
                    psm=RECOGNITION_PSM,
                )
                if full.strip():
                    text = full
            except Exception:
                pass
            return regions, results, text, (time.perf_counter() - t0) * 1000

        def done(payload):
            regions, results, text, dt = payload
            self.regions = regions
            boxed = draw_bounding_boxes(self.original_image, self.regions)
            self.view_tabs.set("Detection")
            self.update_preview(boxed, "Text Detection")

            stats = detection_stats(self.regions)
            self.metric_regions.configure(text=str(stats["count"]))
            self.metric_confidence.configure(
                text=f'{stats["mean_confidence"]:.1f} %'
            )
            self._update_time(dt)
            self._apply_recognition_text(results, text)
            self._set_status(
                f'Text Detection: {stats["count"]} regions in {dt:.0f} ms'
            )

        self._run_async("Detection", work, done)

    def do_recognize(self) -> None:
        if not self._require_image():
            return
        if not self.regions:
            self.do_detect()
            return

        settings = self._ui_settings()
        t0 = time.perf_counter()

        def work():
            results, text = self._recognize_text(
                prefer_full_page=True,
                lang=settings["lang"],
            )
            return results, text, (time.perf_counter() - t0) * 1000

        def done(payload):
            results, text, dt = payload
            self._apply_recognition_text(results, text)
            self._update_time(dt)
            self._set_status(f"OCR Completed ({dt:.0f} ms)")

        self._run_async("Recognition", work, done)

    def do_full_pipeline(self) -> None:
        if not self._require_image():
            return

        lang = self._ui_settings()["lang"]
        t0 = time.perf_counter()

        def work():
            gray = grayscale_conversion(self.original_image)
            denoised = noise_reduction(gray)
            binary = thresholding(denoised, method="adaptive")
            regions = detect_text_regions(
                denoised,
                lang=lang,
                normalize=True,
            )
            results = recognize_regions(denoised, regions, lang=lang)
            text = results_to_text(results)
            try:
                full = recognize_full_image(
                    denoised, lang=lang, psm=RECOGNITION_PSM
                )
                if full.strip():
                    text = full
            except Exception:
                pass
            return gray, denoised, binary, regions, results, text

        def done(payload):
            gray, denoised, binary, regions, results, text = payload
            dt = (time.perf_counter() - t0) * 1000

            self.grayscale_image = gray
            self.noise_reduced_image = denoised
            self.thresholded_image = binary
            self.preprocessed_image = binary
            self.regions = regions

            boxed = draw_bounding_boxes(self.original_image, self.regions)
            self.view_tabs.set("Detection")
            self.update_preview(boxed, "Text Detection")

            stats = detection_stats(self.regions)
            self.metric_regions.configure(text=str(stats["count"]))
            self.metric_confidence.configure(
                text=f'{stats["mean_confidence"]:.1f} %'
            )
            self._apply_recognition_text(results, text)
            self._update_time(dt)
            self._set_status(
                f'OCR Completed — {stats["count"]} regions in {dt:.0f} ms'
            )

        self._run_async("Full pipeline", work, done)

    def save_text(self) -> None:
        text = self.text_box.get("1.0", "end").strip()
        if not text or text == "(no text recognized)":
            messagebox.showinfo("Nothing to save", "No text to save.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text file", "*.txt"), ("All files", "*.*")],
            title="Save recognized text",
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        self._set_status(f"Saved to {os.path.basename(path)}")

    def clear(self) -> None:
        self.original_image = None
        self._reset_preprocessing_state()
        self.regions = []
        self.results = []
        self.current_image_path = None
        self.displayed_image = None
        self._ctk_image = None
        self.text_box.delete("1.0", "end")
        self.view_tabs.set("Original")
        self._clear_image_label()
        self.file_label.configure(
            text="No image selected — or drag & drop onto the preview",
            text_color="gray60",
        )
        self.metric_regions.configure(text="0")
        self.metric_confidence.configure(text="0.0 %")
        self.metric_time.configure(text="0 ms")
        self._set_status("Cleared.")

    # --------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------
    def _init_placeholder_image(self) -> None:
        """Create a tiny placeholder so the preview label never holds a dead image ref."""
        blank = Image.new("RGB", (1, 1), color=(26, 26, 26))
        self._placeholder_ctk = ctk.CTkImage(
            light_image=blank,
            dark_image=blank,
            size=(1, 1),
        )
        self._keep_image_ref(self._placeholder_ctk)

    def _keep_image_ref(self, image: ctk.CTkImage) -> ctk.CTkImage:
        """Retain CTkImage objects so Tkinter does not garbage-collect them."""
        self._image_refs.append(image)
        if len(self._image_refs) > 30:
            self._image_refs = self._image_refs[-30:]
        return image

    def _on_preview_resize(self, event) -> None:
        """Redraw the preview when the user resizes the window."""
        if event.widget is not self.image_frame:
            return
        new_size = (
            max(PREVIEW_MIN_W, event.width - 8),
            max(PREVIEW_MIN_H, event.height - 8),
        )
        if new_size == self._preview_size:
            return
        self._preview_size = new_size
        if self.displayed_image is not None:
            self._show_image(self.displayed_image)

    def _clear_image_label(self) -> None:
        """Reset the preview without leaving a stale PhotoImage on the label."""
        if self._placeholder_ctk is not None:
            self.image_label.configure(
                image=self._placeholder_ctk,
                text=DROP_HINT,
            )
            self.image_label.image = self._placeholder_ctk
        else:
            self.image_label.configure(text=DROP_HINT)

    def _render_thumbnail(
        self,
        image: Optional[np.ndarray],
        max_w: int,
        max_h: int,
    ) -> Optional[ctk.CTkImage]:
        """Build a scaled CTkImage for the processing-steps comparison window."""
        if image is None or image.size == 0:
            return None

        if len(image.shape) == 2:
            display = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            display = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        h, w = display.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        if scale < 1.0:
            display = cv2.resize(
                display, (new_w, new_h), interpolation=cv2.INTER_AREA
            )

        pil = Image.fromarray(display)
        return ctk.CTkImage(
            light_image=pil,
            dark_image=pil,
            size=(new_w, new_h),
        )

    @staticmethod
    def _read_image(path: str) -> Optional[np.ndarray]:
        """Load an image; supports Unicode paths on Windows."""
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def _on_view_change(self, value: str) -> None:
        if value == "Original" and self.original_image is not None:
            self.update_preview(self.original_image, "Original")
        elif value == "Grayscale":
            if self.grayscale_image is not None:
                self.update_preview(self.grayscale_image, "Grayscale")
            else:
                self._set_status("Apply Grayscale Conversion first.")
        elif value == "Noise Reduced":
            if self.noise_reduced_image is not None:
                self.update_preview(self.noise_reduced_image, "Noise Reduction")
            else:
                self._set_status("Apply Noise Reduction first.")
        elif value == "Thresholded":
            if self.thresholded_image is not None:
                self.update_preview(self.thresholded_image, "Thresholding")
            else:
                self._set_status("Apply Thresholding first.")
        elif value == "Detection" and self.original_image is not None:
            if self.regions:
                self.update_preview(
                    draw_bounding_boxes(self.original_image, self.regions),
                    "Text Detection",
                )
            else:
                self._set_status("Run Detect first to see bounding boxes.")

    def _show_image(self, image: np.ndarray) -> None:
        if image is None or image.size == 0:
            return

        if len(image.shape) == 2:
            display = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            display = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        h, w = display.shape[:2]
        if h < 1 or w < 1:
            return

        max_w, max_h = self._preview_size
        scale = min(max_w / w, max_h / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        if abs(scale - 1.0) > 0.01:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            display = cv2.resize(display, (new_w, new_h), interpolation=interp)

        pil = Image.fromarray(display.copy())
        new_ctk = ctk.CTkImage(
            light_image=pil,
            dark_image=pil,
            size=(new_w, new_h),
        )
        self._ctk_image = self._keep_image_ref(new_ctk)
        try:
            self.image_label.configure(image=self._ctk_image, text="")
            self.image_label.image = self._ctk_image
        except Exception:
            self.image_label.configure(text="Preview unavailable")
        self.displayed_image = image

    def _require_image(self) -> bool:
        if self._busy:
            self._set_status("Please wait — a step is already running.")
            return False
        if self.original_image is None:
            messagebox.showwarning("No image", "Please load an image first.")
            return False
        return True

    def _update_time(self, ms: float) -> None:
        self.metric_time.configure(text=f"{ms:.0f} ms")

    def _set_status(self, text: str) -> None:
        self.status.configure(text=text)


def launch_gui() -> None:
    """Start the application's event loop."""
    app = OCRApp()
    app.mainloop()
