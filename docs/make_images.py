"""Regenerates the README images from synthetic photos (no personal data):

    python docs/make_images.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from slidescanner import core  # noqa: E402
from synth import make_photo  # noqa: E402

OUT = ROOT / "docs"
ACCENTS = [(170, 90, 40), (60, 140, 230), (120, 60, 150), (70, 150, 60)]


def demo():
    img, _ = make_photo(5, accent=ACCENTS[0])
    res = core.find_slide(img)
    q = res["quad"]
    vis = img.copy()
    cv2.polylines(vis, [q.astype(np.int32)], True, (90, 220, 120), 5, cv2.LINE_AA)
    for p in q:
        cv2.circle(vis, tuple(int(v) for v in p), 12, (90, 220, 120), -1, cv2.LINE_AA)
    flat = core.warp(img, q, core.guess_aspect(q), 960)
    h = 540
    left = cv2.resize(vis, (int(vis.shape[1] * h / vis.shape[0]), h), interpolation=cv2.INTER_AREA)
    right = cv2.resize(flat, (int(flat.shape[1] * h / flat.shape[0]), h), interpolation=cv2.INTER_AREA)
    gap = np.full((h, 90, 3), 30, np.uint8)
    cv2.arrowedLine(gap, (15, h // 2), (75, h // 2), (220, 220, 220), 4, cv2.LINE_AA, tipLength=0.35)
    cv2.imwrite(str(OUT / "demo.png"), np.hstack([left, gap, right]))


def screenshot(tmp):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    os.environ["SLIDESCANNER_DATASET"] = str(tmp / "ds")
    from slidescanner import gui

    gui.QSettings = lambda *a: QSettings(str(tmp / "settings.ini"), QSettings.IniFormat)  # not the real ones
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(gui.STYLE)
    paths = []
    for s in range(8):
        p = tmp / f"photo_{s + 1}.jpg"
        cv2.imwrite(str(p), make_photo(s, accent=ACCENTS[s % 4])[0])
        paths.append(p)
    w = gui.MainWindow()
    w.resize(1440, 860)
    w.show()
    w.add_paths(paths)
    w.scan.wait(60_000)
    for _ in range(20):
        app.processEvents()
    w.list.setCurrentRow(1)
    for _ in range(20):
        app.processEvents()
    w.grab().save(str(OUT / "screenshot.png"))
    w.close()


if __name__ == "__main__":
    import tempfile

    demo()
    with tempfile.TemporaryDirectory() as t:
        screenshot(Path(t))
    print("written:", OUT / "demo.png", OUT / "screenshot.png")
