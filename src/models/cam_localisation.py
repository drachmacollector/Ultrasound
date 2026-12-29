"""
src/models/cam_localisation.py

Turns a heat-map into one approximate box, used only for the CAM-box IoU against landmark boxes
(src/localisation/metrics.py).

Steps: scale the map to [0, 1]; threshold it (Otsu by default, or a percentile); keep the largest
connected component, so that scattered hot spots do not stretch the box; take its bounding box; drop
boxes smaller than ``min_area_frac`` of the image. Returns None when no box survives, for example on a
flat map. That is an expected outcome, not an error.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

#: Default thresholding method
DEFAULT_METHOD: str = "otsu"

#: Default percentile cutoff (used only when method="percentile")
DEFAULT_PERCENTILE: float = 80.0

#: Default minimum box area as a fraction of the full frame area
DEFAULT_MIN_AREA_FRAC: float = 0.02


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def cam_to_bbox(
    cam: np.ndarray,
    method: str = DEFAULT_METHOD,
    percentile: float = DEFAULT_PERCENTILE,
    min_area_frac: float = DEFAULT_MIN_AREA_FRAC,
) -> tuple[int, int, int, int] | None:
    """Extract a bounding box from a Grad-CAM heatmap.

    Uses thresholding → largest connected component → bounding rectangle.
    Returns None when the CAM is too diffuse or all-zero; never raises.

    Args:
        cam:           HxW float32 heatmap in [0, 1].  If values are outside
                       this range, they are clipped and normalised before use.
        method:        Thresholding method: "otsu" (default) or "percentile".
        percentile:    Percentile cutoff value (0–100).  Used only when
                       method="percentile".  Default 80.0.
        min_area_frac: Minimum accepted box area as a fraction of HxW.
                       Default 0.02 (2%).  Boxes smaller than this are
                       treated as degenerate and suppressed (returns None).

    Returns:
        (x1, y1, x2, y2) integer pixel coordinates (top-left, bottom-right),
        or None if no meaningful box can be extracted.
    """
    # ------------------------------------------------------------------
    # 0. Input validation + normalisation
    # ------------------------------------------------------------------
    if cam is None:
        return None

    cam = np.asarray(cam, dtype=np.float32)
    if cam.ndim != 2:
        log.warning("cam_to_bbox: expected 2-D array, got shape %s — returning None.", cam.shape)
        return None

    h, w = cam.shape
    frame_area = h * w
    if frame_area == 0:
        return None

    # Clip and normalise to [0, 1] defensively
    cam = np.clip(cam, 0.0, 1.0)
    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max - cam_min < 1e-6:
        # Flat / all-zero CAM — no discriminative region
        log.debug("cam_to_bbox: CAM is flat (range=%.2e) — returning None.", cam_max - cam_min)
        return None

    # Normalize to full [0,1] range so thresholding is consistent
    cam_norm = (cam - cam_min) / (cam_max - cam_min + 1e-8)

    # ------------------------------------------------------------------
    # 1. Convert to uint8 for cv2 thresholding
    # ------------------------------------------------------------------
    cam_u8 = (cam_norm * 255.0).astype(np.uint8)

    # ------------------------------------------------------------------
    # 2. Threshold → binary mask
    # ------------------------------------------------------------------
    try:
        if method == "otsu":
            # cv2.THRESH_OTSU finds the optimal threshold automatically.
            # thresh_val is ignored; we only care about the binary mask.
            _, mask = cv2.threshold(
                cam_u8, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
        elif method == "percentile":
            thresh_val = float(np.percentile(cam_u8, percentile))
            _, mask = cv2.threshold(cam_u8, thresh_val, 255, cv2.THRESH_BINARY)
        else:
            log.warning("cam_to_bbox: unknown method %r — falling back to otsu.", method)
            _, mask = cv2.threshold(
                cam_u8, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
    except Exception as exc:  # noqa: BLE001
        log.debug("cam_to_bbox: threshold failed (%s) — returning None.", exc)
        return None

    if mask is None or mask.max() == 0:
        log.debug("cam_to_bbox: threshold produced empty mask — returning None.")
        return None

    # ------------------------------------------------------------------
    # 3. Largest connected component
    # ------------------------------------------------------------------
    try:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("cam_to_bbox: connectedComponentsWithStats failed (%s).", exc)
        return None

    # Label 0 is the background — skip it
    if num_labels <= 1:
        # Only background found
        return None

    # Find the label with the largest area (excluding background=0)
    # stats[:, cv2.CC_STAT_AREA] gives per-label pixel counts
    component_areas = stats[1:, cv2.CC_STAT_AREA]  # skip background
    best_component = int(np.argmax(component_areas)) + 1  # +1 for background offset

    # ------------------------------------------------------------------
    # 4. Extract bounding box and apply minimum-area filter
    # ------------------------------------------------------------------
    cx = int(stats[best_component, cv2.CC_STAT_LEFT])
    cy = int(stats[best_component, cv2.CC_STAT_TOP])
    cw = int(stats[best_component, cv2.CC_STAT_WIDTH])
    ch = int(stats[best_component, cv2.CC_STAT_HEIGHT])
    box_area = cw * ch

    min_area_px = min_area_frac * frame_area
    if box_area < min_area_px:
        log.debug(
            "cam_to_bbox: box area %d < min threshold %.0f px (%.1f%% of frame) — returning None.",
            box_area, min_area_px, min_area_frac * 100.0,
        )
        return None

    x1 = max(0, cx)
    y1 = max(0, cy)
    x2 = min(w - 1, cx + cw)
    y2 = min(h - 1, cy + ch)

    log.debug(
        "cam_to_bbox: box=(%d,%d,%d,%d)  area=%d px  method=%s",
        x1, y1, x2, y2, box_area, method,
    )
    return (x1, y1, x2, y2)
