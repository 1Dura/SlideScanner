"""
Сбор датасета «фото → 4 угла слайда» для будущего обучения нейросети.

При каждом экспорте из GUI каждое фото, попавшее в презентацию, сохраняется сюда вместе с
финальными углами. Экспорт = пользователь проверил результат, поэтому это подтверждённая разметка.

Структура:
    dataset/
      images/<id>.jpg        копия исходного фото (id = первые 16 символов sha1 файла)
      labels/<id>.json       разметка, см. пример ниже
      README.md

labels/<id>.json:
    {
      "image": "images/<id>.jpg",
      "width": 960, "height": 1280,
      "corners": [[x, y], ...],   # TL, TR, BR, BL в пикселях исходного фото
      "source": "manual" | "auto",  # поправлены руками или детектор угадал сам
      "auto_corners": [[x, y], ...] | null,  # что предложил детектор (null — не нашёл)
      "original_name": "photo_26_....jpg",
      "updated": "2026-11-26T12:00:00"
    }

Одно и то же фото (по содержимому) не дублируется — разметка просто обновляется.
"""
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

README = __doc__


def default_root() -> Path:
    """Куда GUI складывает датасет: $SLIDESCANNER_DATASET или папка данных пользователя."""
    env = os.environ.get("SLIDESCANNER_DATASET")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "SlideScanner" / "dataset"


def file_id(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def count(root: Path) -> int:
    d = Path(root) / "labels"
    return sum(1 for _ in d.glob("*.json")) if d.is_dir() else 0


def save_examples(root: Path, examples) -> tuple[int, int]:
    """examples: итерируемое из dict(path, corners, auto_corners, status, width, height).
    Возвращает (новых, обновлённых)."""
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    readme = root / "README.md"
    if not readme.exists():
        readme.write_text(README.strip() + "\n", encoding="utf-8")

    new = updated = 0
    for ex in examples:
        src = Path(ex["path"])
        fid = file_id(src)
        ext = src.suffix.lower() or ".jpg"
        img_rel = f"images/{fid}{ext}"
        if not (root / img_rel).exists():
            shutil.copy2(src, root / img_rel)
        label_path = root / "labels" / f"{fid}.json"
        existed = label_path.exists()
        auto = ex.get("auto_corners")
        label = {
            "image": img_rel,
            "width": int(ex["width"]),
            "height": int(ex["height"]),
            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in ex["corners"]],
            "source": "manual" if ex.get("status") == "manual" else "auto",
            "auto_corners": None if auto is None else
            [[round(float(x), 1), round(float(y), 1)] for x, y in auto],
            "original_name": src.name,
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
        tmp = label_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(label, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(label_path)  # атомарно: не оставим битый json, если что-то упадёт
        updated += existed
        new += not existed
    return new, updated
