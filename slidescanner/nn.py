"""
Нейросетевой детектор углов слайда — инференс без PyTorch (OpenCV DNN + ONNX).

Модель: ResNet18 + FPN-декодер → 4 карты «где угол» (TL, TR, BR, BL) с шагом 4 px.
Обучение: training/train_corners.py (нужен PyTorch), результат — slidescanner/models/slide_corners.onnx.
"""
from pathlib import Path

import cv2
import numpy as np

INPUT = 512          # сторона квадратного входа сети
STRIDE = 4           # шаг тепловой карты относительно входа
MODEL_PATH = Path(__file__).resolve().parent / "models" / "slide_corners.onnx"


# ---------------------------------------------------------------- геометрия (общая с обучением)

def letterbox_matrix(w, h, size=INPUT):
    """Матрица 3x3: исходное фото → квадрат size×size (вписать по центру с полями)."""
    s = size / max(w, h)
    ox, oy = (size - w * s) / 2, (size - h * s) / 2
    return np.array([[s, 0, ox], [0, s, oy], [0, 0, 1]], np.float64)


def apply_h(H, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def decode_heatmaps(logits, win=2):
    """logits: (4, h, w). Возвращает (corners в координатах входа, уверенность 0..1 для каждого угла).
    Координата = soft-argmax в окне вокруг пика (субпиксельная точность, устойчиво к шуму)."""
    k, h, w = logits.shape
    pts, conf = np.zeros((k, 2), np.float32), np.zeros(k, np.float32)
    for i in range(k):
        m = logits[i].astype(np.float64)
        p = np.exp(m - m.max())
        p /= p.sum()
        y, x = np.unravel_index(np.argmax(p), p.shape)
        y0, y1, x0, x1 = max(0, y - win), min(h, y + win + 1), max(0, x - win), min(w, x + win + 1)
        patch = p[y0:y1, x0:x1]
        ys, xs = np.mgrid[y0:y1, x0:x1]
        mass = patch.sum()
        cx = (xs * patch).sum() / mass
        cy = (ys * patch).sum() / mass
        pts[i] = ((cx + 0.5) * STRIDE, (cy + 0.5) * STRIDE)
        conf[i] = mass  # доля вероятности возле пика: ~1 — уверенно, мало — сеть «размазана»
    return pts, conf


def preprocess(img_bgr, size=INPUT):
    h, w = img_bgr.shape[:2]
    H = letterbox_matrix(w, h, size)
    canvas = cv2.warpAffine(img_bgr, H[:2], (size, size), flags=cv2.INTER_AREA,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None], H


# ---------------------------------------------------------------- инференс

class CornerNet:
    def __init__(self, path=MODEL_PATH):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def predict(self, img_bgr):
        """Возвращает (corners TL,TR,BR,BL в пикселях фото, уверенность = минимум по 4 углам)."""
        blob, H = preprocess(img_bgr)
        self.net.setInput(blob)
        logits = self.net.forward()[0]
        pts, conf = decode_heatmaps(logits)
        return apply_h(np.linalg.inv(H), pts).astype(np.float32), float(conf.min())


_model = None
_model_failed = False


def get_model():
    """Ленивая загрузка; None, если файла модели нет или OpenCV не смог её прочитать."""
    global _model, _model_failed
    if _model is None and not _model_failed:
        if MODEL_PATH.exists():
            try:
                _model = CornerNet()
            except Exception:
                _model_failed = True
        else:
            _model_failed = True
    return _model
