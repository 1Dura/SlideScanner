"""Smoke test: the window opens, scans photos in the background and fills the list."""
import os

import cv2
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from synth import make_photo  # noqa: E402


def test_gui_scans_photos(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDESCANNER_DATASET", str(tmp_path / "ds"))
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from slidescanner import gui

    # keep the user's real app settings (registry on Windows) untouched
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *a: QSettings(ini, QSettings.IniFormat))

    app = QApplication.instance() or QApplication([])
    paths = []
    for s in range(3):
        p = tmp_path / f"img_{s}.jpg"
        cv2.imwrite(str(p), make_photo(s)[0])
        paths.append(p)

    w = gui.MainWindow()
    w.add_paths(paths)
    w.scan.wait(60_000)
    app.processEvents()
    assert len(w.slides) == 3
    assert all(s.quad is not None for s in w.slides)
    w.close()
