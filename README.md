# SlideScanner

[![CI](https://github.com/1Dura/SlideScanner/actions/workflows/ci.yml/badge.svg)](https://github.com/1Dura/SlideScanner/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Turn phone photos of lecture slides into a clean, straightened PDF or PPTX deck.**

You snap the projector screen from your seat, at an angle, with heads in the way. SlideScanner finds each
slide, flattens the perspective, drops near-duplicate shots and builds a presentation. A desktop app lets you
fix any corner in a couple of seconds.

![From a photo to a flat slide](docs/demo.png)

![The desktop app](docs/screenshot.png)

<sub>The images above come from synthetic photos (`docs/make_images.py`). The UI is in Russian.</sub>

## Features

- **Two detectors working together.**
  - A classic OpenCV detector looks at colour/brightness masks, collects candidate quadrilaterals and scores them by shape, fill and contrast with the area around them.
  - A small **neural network** (ResNet18 + FPN, predicts 4 corner heatmaps) runs on the same photo.
  - When both agree, the result is almost certainly right (green). When they disagree, the photo is flagged for review (amber) and **N** switches between the two answers.
- **A corner editor with a magnifier.** Drag any corner and see the straightened slide update live.
- **Duplicate and blur handling.** Perceptual hashing finds repeated shots of the same slide and keeps the sharpest one.
- **Export to PDF or PPTX**, with optional enhancement (CLAHE, denoise and a gentle sharpen).
- **Takes a zip, a folder or single files.** Drag and drop works. Photos are sorted naturally (`photo_2` comes before `photo_10`) or by EXIF time.
- **Builds its own dataset.** Every export can save the photo and its confirmed corners, so the network can be retrained on your own lecture halls.
- **No PyTorch at runtime.** The model ships as ONNX and runs through `cv2.dnn` in about 0.1 s per photo on a CPU.

## Install

```bash
git clone https://github.com/1Dura/SlideScanner.git
cd SlideScanner
pip install -e ".[gui]"
```

Requires Python 3.10+. Windows, Linux and macOS are supported (CI runs on Windows and Ubuntu).

## Usage

### Desktop app

```bash
slidescanner-gui                 # or: python -m slidescanner.gui
slidescanner-gui lecture.zip     # open photos straight away
```

On Windows you can also double-click `SlideScanner.bat`, or drag a zip or folder onto it.

| Key | Action |
|---|---|
| ↑ / ↓ | previous / next photo |
| Space, Delete | include / exclude the slide |
| N | switch between the classic and the neural-network answer |
| R | reset corners to the automatic result |
| Ctrl+O / Ctrl+E / Ctrl+N | add photos / export / clear |

### Command line

```bash
slidescanner lecture.zip -f pdf                 # → lecture.pdf
slidescanner photos/ -f both -o lecture-03      # PDF and PPTX
slidescanner photos/ --detector classic         # classic only (auto | classic | nn)
slidescanner photos/ --manual                   # click the corners yourself where detection failed
slidescanner photos/ --debug                    # save images with the detected outlines
```

Run `slidescanner --help` for all options: aspect ratio, output width, sorting, duplicate threshold and
others.

## How it works

```
photo ─┬─ classic detector ── HSV masks → contours → quads → score(shape, fill, ring contrast)
       │                                                          │
       └─ CornerNet (ONNX) ── 512² letterbox → 4 heatmaps → soft-argmax
                                                                  │
                         agree (< 2% of diagonal)? ── yes → classic corners   (green)
                                                   └─ no  → preferred method  (amber: "check")
                                                                  │
                         perspective warp → aspect snap (4:3 / 16:9 / 16:10) → enhance → dedup → PDF/PPTX
```

### How good is the neural network?

I trained it on ~300 labelled photos from 4 lecture halls and checked it with leave-one-lecture-out
cross-validation: each hall is hidden from training in turn and then tested. A corner counts as correct when it
is within 2% of the photo diagonal.

| Test set | Network | Classic |
|---|---|---|
| A new lecture in a hall similar to the training ones | 41 / 41 | 41 / 41 |
| Hall the network never saw (A) | **62–81%** | 0% |
| Hall the network never saw (B) | **43–49%** | 29% |
| Hall the network never saw (C: 4:3 slide inside a 16:9 screen) | 0% | 99% |

Neither method wins everywhere, which is why the app runs both and asks you to check only when they disagree.
Taking whichever of the two is right would give 72–77% on unseen halls. The network gets better as the dataset
grows.

## Training your own model

1. In the app, turn on **⋯ → «Собирать датасет при экспорте»** (collect dataset on export). Each export then saves the photos and their final corners to
   the dataset folder (**⋯ → «Открыть папку датасета»**). By default this is
   `%LOCALAPPDATA%\SlideScanner\dataset` on Windows or `~/.local/share/SlideScanner/dataset` on Linux. Set
   `SLIDESCANNER_DATASET` to change it.
2. Train:

   ```bash
   pip install -r training/requirements.txt          # torch, torchvision, onnx
   python training/train_corners.py --cv             # honest per-lecture cross-validation
   python training/train_corners.py                  # train on everything → slidescanner/models/slide_corners.onnx
   ```

   About 7 minutes on an RTX 4060. Augmentation includes random homographies, photometric jitter, occluders and
   flips.

The dataset format is documented in [`slidescanner/dataset.py`](slidescanner/dataset.py). Photos stay on your
machine: `.gitignore` keeps `dataset/` and image files out of the repository.

## Project layout

```
slidescanner/
  core.py        classic detector, warp/enhance/dedup, PDF/PPTX export, CLI
  nn.py          ONNX corner network inference (OpenCV DNN)
  gui.py         PySide6 desktop app
  dataset.py     dataset collection from confirmed exports
  models/        slide_corners.onnx
training/        PyTorch training and cross-validation
tests/           pytest suite on synthetic photos (tests/synth.py)
docs/            README images and the script that renders them
```

## Development

```bash
pip install -e ".[gui,dev]"
pytest
ruff check .
```

## License

[MIT](LICENSE)
