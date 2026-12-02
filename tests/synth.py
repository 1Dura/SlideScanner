"""Synthetic 'photo of a projected slide' generator with known ground-truth corners.

Real lecture photos are private, so tests (and the README demo) use these instead.
"""
import cv2
import numpy as np


def make_slide(w=800, h=600, accent=(170, 90, 40), seed=0):
    """A flat slide: white background, coloured title bar, a few 'text lines' and a bar chart."""
    rng = np.random.default_rng(seed)
    s = np.full((h, w, 3), 245, np.uint8)
    cv2.rectangle(s, (0, 0), (w, int(h * 0.16)), accent, -1)
    cv2.putText(s, f"Lecture {seed + 1}", (int(w * 0.05), int(h * 0.11)), cv2.FONT_HERSHEY_SIMPLEX,
                h / 300, (255, 255, 255), max(2, h // 200), cv2.LINE_AA)
    y = int(h * 0.26)
    for _ in range(5):
        x1 = int(w * rng.uniform(0.45, 0.55))
        cv2.circle(s, (int(w * 0.07), y - 6), 6, accent, -1)
        cv2.rectangle(s, (int(w * 0.1), y - 12), (x1, y), (60, 60, 60), -1)
        y += int(h * 0.12)
    for i in range(4):
        bh = int(h * rng.uniform(0.15, 0.45))
        x = int(w * (0.62 + i * 0.08))
        cv2.rectangle(s, (x, int(h * 0.85) - bh), (x + int(w * 0.05), int(h * 0.85)), accent, -1)
    return s


def make_photo(seed=0, size=(1280, 960), accent=(170, 90, 40)):
    """Returns (photo BGR, true corners TL,TR,BR,BL as float32 (4,2))."""
    rng = np.random.default_rng(seed)
    W, H = size
    # dim lecture room: dark gradient + noise + a desk at the bottom
    yy = np.linspace(0, 1, H)[:, None, None]
    room = (40 + 30 * yy + rng.normal(0, 6, (H, W, 3))).clip(0, 255).astype(np.uint8)
    cv2.rectangle(room, (0, int(H * 0.82)), (W, H), (35, 55, 80), -1)

    slide = make_slide(seed=seed, accent=accent)
    sh, sw = slide.shape[:2]
    cx, cy = W * rng.uniform(0.45, 0.55), H * rng.uniform(0.42, 0.47)
    hw = W * rng.uniform(0.26, 0.33)
    hh = hw * sh / sw  # keep the slide's own aspect ratio (4:3)

    def j():
        return rng.uniform(-0.04, 0.04) * W

    corners = np.float32([[cx - hw + j(), cy - hh + j()], [cx + hw + j(), cy - hh + j()],
                          [cx + hw + j(), cy + hh + j()], [cx - hw + j(), cy + hh + j()]])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]), corners)
    warped = cv2.warpPerspective(slide, M, (W, H))
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (W, H))
    photo = np.where(mask[..., None] > 127, warped, room)
    photo = cv2.GaussianBlur(photo, (3, 3), 0)
    return photo, corners
