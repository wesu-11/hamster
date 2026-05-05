"""
overlay.py — Utility to alpha-blend a transparent PNG onto a video frame.
"""

import cv2
import numpy as np


def overlay_png(background, overlay_img, x, y, width=None, height=None):
    """
    Alpha-blend `overlay_img` (with transparency) onto `background` at position (x, y).

    Args:
        background: The base frame (BGR, numpy array).
        overlay_img: The overlay image (BGR or BGRA). If it has no alpha channel,
                     it is blended without transparency.
        x: X-coordinate (top-left) where the overlay is placed.
        y: Y-coordinate (top-left) where the overlay is placed.
        width: Optional — resize overlay to this width.
        height: Optional — resize overlay to this height.

    Returns:
        The composited frame (background is modified in-place and returned).
    """
    if overlay_img is None or background is None:
        return background

    # Resize if dimensions are provided
    if width is not None and height is not None:
        overlay_img = cv2.resize(overlay_img, (width, height), interpolation=cv2.INTER_AREA)

    h, w = overlay_img.shape[:2]
    bg_h, bg_w = background.shape[:2]

    # Clamp to stay within frame boundaries
    if x < 0:
        overlay_img = overlay_img[:, -x:]
        w += x
        x = 0
    if y < 0:
        overlay_img = overlay_img[-y:, :]
        h += y
        y = 0
    if x + w > bg_w:
        w = bg_w - x
        overlay_img = overlay_img[:, :w]
    if y + h > bg_h:
        h = bg_h - y
        overlay_img = overlay_img[:h, :]

    if w <= 0 or h <= 0:
        return background

    # Extract alpha channel if present
    if overlay_img.shape[2] == 4:
        # BGRA image
        alpha = overlay_img[:, :, 3].astype(np.float32) / 255.0
        overlay_bgr = overlay_img[:, :, :3]
    else:
        # No alpha — fully opaque
        alpha = np.ones((h, w), dtype=np.float32)
        overlay_bgr = overlay_img

    alpha_3ch = np.stack([alpha] * 3, axis=-1)

    roi = background[y:y + h, x:x + w].astype(np.float32)
    blended = (overlay_bgr.astype(np.float32) * alpha_3ch +
               roi * (1.0 - alpha_3ch))

    background[y:y + h, x:x + w] = blended.astype(np.uint8)

    return background
