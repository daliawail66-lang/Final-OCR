"""
Text detection module.

Text detection is the first stage of the OCR pipeline. Its goal is to
*locate* regions of an image that contain text, producing bounding boxes
around each word or line. It does NOT try to read the characters.

This implementation uses Tesseract's internal layout analyzer, exposed
through `pytesseract.image_to_data()`. The image is first converted into an
OCR-friendly grayscale representation. Tesseract then performs its own
binarization and connected-component analysis: it groups neighboring dark
pixels into candidate characters, then clusters them into words and text
lines based on geometry. Each candidate is scored with a confidence value.

Typology (see Chapter 10 of Tripathi et al., Smart Text Reader System):
    Detection methods = Classical ML (sliding window, connected components)
                      U Deep learning (bounding-box regression, segmentation,
                        hybrid)
    Tesseract falls in the "connected components" branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import pytesseract
from pytesseract import Output


@dataclass
class TextRegion:
    """A single detected text region (word-level)."""

    x: int
    y: int
    w: int
    h: int
    text: str
    confidence: float
    block_num: int = 0
    line_num: int = 0
    word_num: int = 0
    level: int = 5

    @property
    def bbox(self) -> tuple:
        """Return the bounding box as (x, y, w, h)."""
        return (self.x, self.y, self.w, self.h)


def detect_text_regions(
    image: np.ndarray,
    confidence_threshold: float = 30.0,
    lang: str = "eng",
    psm: int = 6,
    min_width: int = 2,
    min_height: int = 4,
    min_area: int = 12,
    normalize: bool = True,
) -> List[TextRegion]:
    """
    Detect all word-level text regions in an image.

    Internally calls Tesseract's full analysis pipeline, which performs
    layout analysis AND character recognition with full-page context.
    The returned `TextRegion` objects therefore contain *already-recognized*
    text in their `text` attribute, which can be used directly without any
    further OCR call.

    The block/line/word numbers returned by Tesseract are also preserved;
    they are the most reliable way to reconstruct the original reading
    order.

    Parameters
    ----------
    image : np.ndarray
        Grayscale or BGR image.
    confidence_threshold : float
        Minimum Tesseract confidence (0-100) to keep a region.
    lang : str
        Tesseract language model (e.g. "eng", "fra", "ara").
    psm : int
        Tesseract page segmentation mode. ``6`` is appropriate for most
        single-page/label text captured by a camera. Use ``3`` for fully
        automatic layout analysis on complex pages.
    min_width, min_height, min_area : int
        Geometric filters that remove tiny blobs and punctuation-like noise
        before the recognition stage consumes the regions.
    normalize : bool
        If True, prepares the image with grayscale conversion, local contrast
        normalization and OCR-friendly resizing before calling Tesseract.

    Returns
    -------
    List[TextRegion]
        One entry per detected word-level region.
    """
    if image is None:
        raise ValueError("Input image is None.")

    if normalize:
        ocr_image, scale = _prepare_for_tesseract(image)
    else:
        ocr_image, scale = image, 1.0
    config = (
        f"--oem 3 --psm {psm} "
        "-c preserve_interword_spaces=1 "
        "-c user_defined_dpi=300"
    )

    data = pytesseract.image_to_data(
        ocr_image,
        lang=lang,
        config=config,
        output_type=Output.DICT,
    )

    regions: List[TextRegion] = []
    n = len(data["text"])

    for i in range(n):
        level = _safe_int(_value_at(data, "level", i, 5), default=5)
        if level != 5:
            continue

        conf = _safe_float(data["conf"][i], default=-1.0)
        if conf < confidence_threshold:
            continue

        text = data["text"][i].strip()
        if not text:
            continue

        x, y, w, h = _rescale_bbox(
            int(data["left"][i]),
            int(data["top"][i]),
            int(data["width"][i]),
            int(data["height"][i]),
            scale,
        )
        if w < min_width or h < min_height or (w * h) < min_area:
            continue

        regions.append(
            TextRegion(
                x=x,
                y=y,
                w=w,
                h=h,
                text=text,
                confidence=conf,
                block_num=_safe_int(_value_at(data, "block_num", i, 0)),
                line_num=_safe_int(_value_at(data, "line_num", i, 0)),
                word_num=_safe_int(_value_at(data, "word_num", i, 0)),
                level=level,
            )
        )

    return sort_regions_reading_order(regions)


def _prepare_for_tesseract(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Prepare an image for Tesseract's layout analyzer.

    Recognition in this project still uses the grayscale/full-page image.
    Detection gets a lightly enhanced copy so Tesseract can locate text more
    consistently without changing the original coordinates shown in the GUI.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = gray.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.medianBlur(enhanced, 3)

    height = enhanced.shape[0]
    target_min_height = 900
    target_max_height = 1800
    scale = 1.0
    if 0 < height < target_min_height:
        scale = target_min_height / height
    elif height > target_max_height:
        scale = target_max_height / height

    if scale != 1.0:
        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        enhanced = cv2.resize(
            enhanced,
            None,
            fx=scale,
            fy=scale,
            interpolation=interpolation,
        )

    return enhanced, scale


def _rescale_bbox(
    x: int, y: int, w: int, h: int, scale: float
) -> Tuple[int, int, int, int]:
    """Map a bounding box from the OCR image back to original-image pixels."""
    if scale == 1.0:
        return x, y, w, h

    inv = 1.0 / scale
    return (
        max(0, int(round(x * inv))),
        max(0, int(round(y * inv))),
        max(1, int(round(w * inv))),
        max(1, int(round(h * inv))),
    )


def _value_at(data: dict, key: str, index: int, default):
    values = data.get(key)
    if values is None or index >= len(values):
        return default
    return values[index]


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def sort_regions_reading_order(regions: List[TextRegion]) -> List[TextRegion]:
    """Sort regions by Tesseract's reading order, then by their coordinates."""
    return sorted(
        regions,
        key=lambda r: (
            r.block_num,
            r.line_num,
            r.word_num,
            r.y,
            r.x,
        ),
    )


def draw_bounding_boxes(
    image: np.ndarray,
    regions: List[TextRegion],
    color: tuple = (0, 255, 0),
    thickness: int = 2,
    show_confidence: bool = False,
) -> np.ndarray:
    """
    Draw bounding boxes around the detected regions (for visualization).

    Parameters
    ----------
    image : np.ndarray
        Original image (BGR or grayscale). Grayscale is converted to BGR.
    regions : List[TextRegion]
        Regions returned by `detect_text_regions`.
    color : tuple
        Box color in BGR. Default: green.
    thickness : int
        Line thickness in pixels.
    show_confidence : bool
        If True, overlay the confidence value above each box.
    """
    output = image.copy()
    if len(output.shape) == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    for region in regions:
        x, y, w, h = region.bbox
        cv2.rectangle(output, (x, y), (x + w, y + h), color, thickness)

        if show_confidence:
            label = f"{region.confidence:.0f}%"
            cv2.putText(
                output,
                label,
                (x, max(y - 5, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    return output


def detection_stats(regions: List[TextRegion]) -> dict:
    """Compute simple statistics over the detected regions."""
    if not regions:
        return {
            "count": 0,
            "mean_confidence": 0.0,
            "min_confidence": 0.0,
            "max_confidence": 0.0,
        }

    confs = [r.confidence for r in regions]
    return {
        "count": len(regions),
        "mean_confidence": float(np.mean(confs)),
        "min_confidence": float(np.min(confs)),
        "max_confidence": float(np.max(confs)),
    }
