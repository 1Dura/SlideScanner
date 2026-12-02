import zipfile

import cv2
import numpy as np
import pytest

from slidescanner import core
from synth import make_photo

SEEDS = range(6)


def err_pct(q, gt, img):
    return float(np.abs(np.asarray(q) - gt).max() / np.hypot(*img.shape[:2]) * 100)


def test_order_corners_is_tl_tr_br_bl():
    pts = np.float32([[90, 80], [10, 5], [100, 0], [0, 90]])
    q = core.order_corners(pts)
    assert q.tolist() == [[10, 5], [100, 0], [90, 80], [0, 90]]


@pytest.mark.parametrize("seed", SEEDS)
def test_classic_detector_finds_synthetic_slide(seed):
    img, gt = make_photo(seed)
    q = core.detect_slide(img)
    assert q is not None
    assert err_pct(q, gt, img) < 2.0


def test_find_slide_returns_both_candidates():
    img, gt = make_photo(0)
    res = core.find_slide(img)
    assert set(res) == {"quad", "method", "agree", "cands"}
    assert res["method"] in ("classic", "nn")
    assert res["quad"] is not None and err_pct(res["quad"], gt, img) < 2.0
    nn = res["cands"]["nn"]
    if nn is not None:  # the ONNX model ships with the repo; keep the test meaningful without it too
        assert nn.shape == (4, 2)
        assert res["agree"] in (True, False)


def test_find_slide_without_nn():
    img, _ = make_photo(1)
    res = core.find_slide(img, use_nn=False)
    assert res["cands"]["nn"] is None and res["method"] == "classic" and res["agree"] is None


def test_warp_size_and_aspect():
    img, gt = make_photo(2)
    out = core.warp(img, gt, 4 / 3, 800)
    assert out.shape == (600, 800, 3)
    rect = lambda w, h: np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    assert core.guess_aspect(rect(400, 300)) == pytest.approx(4 / 3)
    assert core.guess_aspect(rect(1600, 900)) == pytest.approx(16 / 9)


def test_dhash_stable_under_small_changes():
    img, _ = make_photo(3)
    a = core.dhash(img)
    b = core.dhash(cv2.GaussianBlur(img, (5, 5), 0))
    c = core.dhash(make_photo(4)[0])
    assert np.count_nonzero(a != b) < np.count_nonzero(a != c)


def test_collect_images_from_zip_natural_order(tmp_path):
    z = tmp_path / "lec.zip"
    with zipfile.ZipFile(z, "w") as f:
        for name in ["photo_10.jpg", "photo_2.jpg", "photo_1.jpg", "notes.txt"]:
            f.writestr(name, b"x")
    tmp = tmp_path / "out"
    tmp.mkdir()
    files = core.collect_images(z, "name", tmp)
    assert [p.name for p in files] == ["photo_1.jpg", "photo_2.jpg", "photo_10.jpg"]


def test_export_pdf_and_pptx(tmp_path):
    slides = [core.warp(*make_photo(s), 4 / 3, 640) for s in range(3)]
    core.save_pdf(slides, tmp_path / "deck.pdf")
    core.save_pptx(slides, tmp_path / "deck.pptx")
    assert (tmp_path / "deck.pdf").read_bytes()[:5] == b"%PDF-"
    from pptx import Presentation
    assert len(Presentation(tmp_path / "deck.pptx").slides) == 3


def test_cli_end_to_end(tmp_path, monkeypatch):
    src = tmp_path / "photos"
    src.mkdir()
    for s in range(3):
        cv2.imwrite(str(src / f"img_{s}.jpg"), make_photo(s)[0])
    out = tmp_path / "deck"
    monkeypatch.setattr("sys.argv", ["slidescanner", str(src), "-f", "both", "-o", str(out), "--no-enhance"])
    core.main()
    assert out.with_suffix(".pdf").exists() and out.with_suffix(".pptx").exists()
