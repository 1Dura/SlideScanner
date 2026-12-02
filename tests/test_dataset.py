import json

import cv2

from slidescanner import dataset
from synth import make_photo


def test_save_examples_roundtrip_and_dedup(tmp_path):
    img, gt = make_photo(0)
    photo = tmp_path / "photo_1.jpg"
    cv2.imwrite(str(photo), img)
    root = tmp_path / "ds"
    ex = dict(path=photo, corners=gt, auto_corners=None, status="manual",
              width=img.shape[1], height=img.shape[0])

    assert dataset.save_examples(root, [ex]) == (1, 0)
    assert dataset.save_examples(root, [ex]) == (0, 1)  # same photo: label updated, not duplicated
    assert dataset.count(root) == 1

    label = json.loads(next((root / "labels").glob("*.json")).read_text(encoding="utf-8"))
    assert label["source"] == "manual" and label["auto_corners"] is None
    assert (root / label["image"]).exists()
    assert len(label["corners"]) == 4


def test_default_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIDESCANNER_DATASET", str(tmp_path / "x"))
    assert dataset.default_root() == tmp_path / "x"
