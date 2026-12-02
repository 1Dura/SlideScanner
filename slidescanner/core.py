"""
SlideScanner CLI — вырезает слайды с фотографий экрана, выравнивает их
и собирает в PDF и/или PPTX.

Примеры:
    slidescanner lectures.zip -f pdf
    slidescanner photos/ -f pptx -o lecture
    slidescanner photos/ -f both --manual      # ручная разметка, где автоматика не справилась
    slidescanner photos/ --debug               # сохранить картинки с найденными рамками

Установка: pip install .  (см. README.md)
"""
import argparse
import io
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.init()  # регистрирует все кодеки Pillow (нужен JPEG для PDF)

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ASPECTS = {"4:3": 4 / 3, "16:9": 16 / 9, "16:10": 16 / 10}
WORK_SIZE = 800  # детекция идёт на уменьшенной копии — быстрее и стабильнее


# ---------------------------------------------------------------- ввод

def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def exif_time(p: Path):
    try:
        exif = Image.open(p).getexif()
        return exif.get_ifd(0x8769).get(36867) or exif.get(306) or ""
    except Exception:
        return ""


def collect_images(src: Path, sort: str, tmp: Path):
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            for name in z.namelist():
                if Path(name).suffix.lower() in IMG_EXT and not name.startswith("__MACOSX"):
                    target = tmp / Path(name).name
                    target.write_bytes(z.read(name))
        src = tmp
    if src.is_file():
        files = [src]
    else:
        files = [p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT]
    if sort == "exif":
        files.sort(key=lambda p: (exif_time(p), natural_key(p)))
    else:
        files.sort(key=natural_key)
    return files


def load_image(p: Path):
    # cv2.imread не умеет в не-ASCII пути на Windows, поэтому через буфер
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:  # например, webp/heic без поддержки в OpenCV
        img = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


# ---------------------------------------------------------------- детекция слайда

def order_corners(pts):
    """Из набора точек берёт крайние по диагоналям: TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)  # TL TR BR BL


def quads_from_contour(cnt):
    """Несколько вариантов 4 углов для контура: упрощение выпуклой оболочки
    и «крайние точки» по диагоналям (устойчивее, когда край слайда изрезан картинками)."""
    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float32)
    out = [order_corners(hull)]  # order_corners по сумме/разности координат = крайние точки
    peri = cv2.arcLength(hull, True)
    for k in np.linspace(0.01, 0.1, 30):
        approx = cv2.approxPolyDP(hull, k * peri, True)
        if len(approx) == 4:
            out.append(order_corners(approx))
            break
        if len(approx) < 4:
            break
    return out


def hue_peaks(hsv, n=3, sat_min=150):
    """Самые частые оттенки среди сильно насыщенных пикселей — кандидаты на цвет фона слайда."""
    sel = (hsv[..., 1] >= sat_min) & (hsv[..., 2] >= 80)
    if sel.sum() < 0.003 * sel.size:
        return []
    hist = np.bincount(hsv[..., 0][sel], minlength=180).astype(float)
    hist = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(11) / 11, "same")[5:-5]
    peaks = []
    for _ in range(n):
        p = int(hist.argmax())
        if hist[p] < 0.002 * sel.size:
            break
        peaks.append(p)
        for d in range(-20, 21):
            hist[(p + d) % 180] = 0
    return peaks


def slide_mask(hsv, hue, width=16):
    """Пиксели фона слайда: нужный оттенок + насыщенность не ниже, чем у типичного пикселя этого цвета.
    Адаптивный порог отсекает подсвеченный экраном потолок и стены — они того же цвета, но бледнее."""
    h, s, v = cv2.split(hsv)
    dh = np.abs(((h.astype(int) - hue + 90) % 180) - 90)
    same_hue = (dh <= width) & (v >= 50)
    core = same_hue & (s >= 150)
    s_thr = max(100, 0.75 * np.median(s[core])) if core.any() else 100
    mask = (same_hue & (s >= s_thr)).astype(np.uint8) * 255
    k = max(3, hsv.shape[1] // 100)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k * 3, k * 3), np.uint8))
    return mask


def bright_masks(hsv):
    """Маски «самого яркого» в кадре для белых/светлых слайдов: экран светится и обычно ярче
    всего вокруг. Порог заранее не известен, поэтому пробуем несколько уровней яркости."""
    v = cv2.GaussianBlur(hsv[..., 2], (5, 5), 0)
    otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    levels = {int(otsu), *(int(x) for x in np.percentile(v, [95, 90, 85, 75, 65]))}
    k = max(3, hsv.shape[1] // 100)
    for t in sorted(levels, reverse=True):
        if t < 90:
            continue
        mask = (v >= t).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        # закрытие крупнее, чем для цвета: тёмный текст и картинки на белом фоне дают «дыры»
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k * 4, k * 4), np.uint8))
        yield mask


def candidates(mask):
    """Самый большой кусок маски + выпуклая оболочка всех крупных кусков
    (когда слайд почти целиком закрыт белой картинкой, фон распадается на полосы)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    if not cnts:
        return []
    out = list(cnts[:3])
    big = [c for c in cnts[1:] if cv2.contourArea(c) > 0.15 * cv2.contourArea(cnts[0])]
    if big:
        out.append(cv2.convexHull(np.vstack([cnts[0], *big])))
    return out


def score_quad(quad, mask, hsv):
    """Насколько четырёхугольник похож на светящийся слайд (0 — совсем не похож)."""
    H, W = mask.shape
    qa = cv2.contourArea(quad)
    if qa < 0.02 * H * W:
        return -1
    tl, tr, br, bl = quad
    widths = (np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    heights = (np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    # у снятого под углом прямоугольника противоположные стороны всё равно близки по длине
    parallel = min(widths) / max(widths) * min(heights) / max(heights)
    ratio = np.mean(widths) / max(np.mean(heights), 1)
    if parallel < 0.5 or not 0.8 < ratio < 2.2:
        return -1
    region = np.zeros_like(mask)
    cv2.fillConvexPoly(region, quad.astype(np.int32), 255)
    inside = region > 0
    v = hsv[..., 2]
    vin = v[inside]
    # «заполненность»: пиксели маски или просто яркие (белые картинки/текст)
    filled = np.mean((mask[inside] > 0) | (vin >= 200))
    if filled < 0.6:
        return -1
    # контраст с полосой вокруг: экран светится, а стена/рамка/потолок рядом темнее.
    # Это отличает слайд от светлого потолка и от стола «того же цвета».
    r = max(5, int(0.03 * max(H, W)))
    ring = (cv2.dilate(region, np.ones((r, r), np.uint8)) > 0) & ~inside
    contrast = (np.mean(vin) - np.mean(v[ring])) / 255 if ring.any() else 0
    if contrast <= 0.03:
        return -1
    return filled ** 2 * parallel * np.sqrt(qa / (H * W)) * (np.mean(vin) / 255) ** 2 * min(1, contrast * 4)


def detect_slide(img, return_score=False):
    """Классический детектор. Возвращает 4 угла слайда (TL, TR, BR, BL) в координатах исходного
    изображения или None; с return_score=True — пару (углы, оценка уверенности)."""
    h, w = img.shape[:2]
    scale = WORK_SIZE / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    masks = [slide_mask(hsv, hue) for hue in hue_peaks(hsv)]  # цветной фон слайда
    masks += list(bright_masks(hsv))                          # белый/светлый слайд
    best, best_score = None, 0
    for mask in masks:
        for cnt in candidates(mask):
            for quad in quads_from_contour(cnt):
                sc = score_quad(quad, mask, hsv)
                if sc > best_score:
                    best, best_score = quad, sc
    q = None if best is None else best / scale
    return (q, float(best_score)) if return_score else q


AGREE_PCT = 2.0  # методы «согласны», если углы расходятся меньше чем на 2% диагонали фото


def find_slide(img, prefer="classic", use_nn=True):
    """Гибрид: классический детектор + нейросеть (если есть slidescanner/models/slide_corners.onnx).

    Возвращает dict:
      quad    — выбранные углы или None,
      method  — "classic" | "nn" | None,
      agree   — True: оба метода нашли одно и то же (почти наверняка верно);
                False: разошлись (стоит проверить); None: сравнивать не с чем,
      cands   — {"classic": углы|None, "nn": углы|None} — оба варианта для переключения.

    prefer — чей вариант брать при разногласии. По проверке на незнакомых аудиториях
    классика права чаще; в аудиториях, которые сеть видела при обучении, — сеть.
    """
    cands = {"classic": detect_slide(img), "nn": None}
    if use_nn:
        try:
            from . import nn as corner_model
            net = corner_model.get_model()
            if net is not None:
                cands["nn"] = net.predict(img)[0]
        except Exception:
            pass  # нет OpenCV DNN / битая модель — работаем одной классикой
    c, n = cands["classic"], cands["nn"]
    if c is not None and n is not None:
        diff = np.abs(c - n).max() / np.hypot(*img.shape[:2]) * 100
        agree = bool(diff < AGREE_PCT)  # обычный bool, не numpy: дальше проверяем через «is False»
        method = "classic" if agree else prefer  # согласны → классика (точно по краям)
    else:
        agree = None
        method = "classic" if c is not None else ("nn" if n is not None else None)
    return dict(quad=None if method is None else cands[method], method=method, agree=agree, cands=cands)


# ---------------------------------------------------------------- выравнивание и обработка

def guess_aspect(q):
    tl, tr, br, bl = q
    wdt = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    hgt = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    r = wdt / max(hgt, 1)
    return min(ASPECTS.values(), key=lambda a: abs(a - r))


def warp(img, q, aspect, out_w):
    out_h = int(round(out_w / aspect))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)).apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    img = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)  # гасит шум/муар экрана
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    return cv2.addWeighted(img, 1.3, blur, -0.3, 0)


def sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def dhash(img, size=16):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()


# ---------------------------------------------------------------- ручной режим

def manual_corners(img, title):
    """Окно, в котором нужно кликнуть 4 угла слайда. Enter — готово, Backspace — сброс, Esc — пропустить."""
    h, w = img.shape[:2]
    scale = min(1.0, 900 / max(h, w))
    view = cv2.resize(img, (int(w * scale), int(h * scale)))
    pts = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    win = f"{title}: кликни 4 угла | Enter=OK Backspace=сброс Esc=пропустить"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = view.copy()
        for p in pts:
            cv2.circle(canvas, p, 6, (0, 255, 255), -1)
        if len(pts) > 1:
            cv2.polylines(canvas, [np.array(pts)], len(pts) == 4, (0, 255, 255), 2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            pts = []
            break
        if key == 8:
            pts.clear()
        if key in (13, 10) and len(pts) == 4:
            break
    cv2.destroyWindow(win)
    return order_corners(np.array(pts) / scale) if len(pts) == 4 else None


# ---------------------------------------------------------------- вывод

def to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def save_pdf(slides, path: Path):
    pages = [to_pil(s) for s in slides]
    pages[0].save(path, save_all=True, append_images=pages[1:], resolution=150, quality=82)


def save_pptx(slides, path: Path):
    from pptx import Presentation
    from pptx.util import Emu

    prs = Presentation()
    h, w = slides[0].shape[:2]
    prs.slide_width = Emu(9144000)  # 10 дюймов
    prs.slide_height = Emu(int(9144000 * h / w))
    blank = prs.slide_layouts[6]
    for s in slides:
        sl = prs.slides.add_slide(blank)
        buf = io.BytesIO()
        to_pil(s).save(buf, format="JPEG", quality=82)
        buf.seek(0)
        sl.shapes.add_picture(buf, 0, 0, prs.slide_width, prs.slide_height)
    prs.save(path)


# ---------------------------------------------------------------- main

def main():
    for stream in (sys.stdout, sys.stderr):  # консоль/пайп в cp1251 не умеет «→» и т.п.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Фото слайдов → ровная презентация (PDF/PPTX)")
    ap.add_argument("input", type=Path, help="папка с фото, отдельное фото или .zip")
    ap.add_argument("-f", "--format", choices=["pdf", "pptx", "both"], default="pdf")
    ap.add_argument("-o", "--output", type=Path, help="имя выходного файла без расширения")
    ap.add_argument("--aspect", choices=["auto", *ASPECTS], default="auto",
                    help="пропорции слайда (auto — угадать по фото)")
    ap.add_argument("--width", type=int, default=1600, help="ширина слайда в пикселях")
    ap.add_argument("--sort", choices=["name", "exif"], default="name",
                    help="порядок: по номеру в имени файла или по времени съёмки")
    ap.add_argument("--no-enhance", action="store_true", help="не улучшать контраст/резкость")
    ap.add_argument("--keep-dupes", action="store_true", help="не удалять повторные снимки одного слайда")
    ap.add_argument("--dupe-threshold", type=float, default=0.12,
                    help="доля различающихся бит хеша, ниже которой кадры считаются дублями")
    ap.add_argument("--manual", action="store_true",
                    help="открыть окно для ручной разметки, если слайд не найден автоматически")
    ap.add_argument("--review", action="store_true", help="ручная разметка для ВСЕХ фото")
    ap.add_argument("--detector", choices=["auto", "classic", "nn"], default="auto",
                    help="auto — классика + нейросеть (если есть модель); classic; nn — только нейросеть")
    ap.add_argument("--debug", action="store_true", help="сохранить фото с найденными рамками")
    ap.add_argument("--images", action="store_true", help="дополнительно сохранить слайды отдельными JPG")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"Не найдено: {args.input}")
    out_base = args.output or Path(args.input.stem if args.input.is_file() else args.input.name)
    debug_dir = Path(str(out_base) + "_debug")
    if args.debug:
        debug_dir.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        files = collect_images(args.input, args.sort, Path(tmp))
        if not files:
            sys.exit("Картинок не найдено")
        print(f"Фото: {len(files)}")

        slides, names, skipped = [], [], []
        for i, f in enumerate(files, 1):
            img = load_image(f)
            if args.review:
                q = None
            elif args.detector == "classic":
                q = detect_slide(img)
            else:
                r = find_slide(img, prefer="nn" if args.detector == "nn" else "classic")
                q = r["cands"]["nn"] if args.detector == "nn" and r["cands"]["nn"] is not None else r["quad"]
                if r["agree"] is False:
                    print(f"  [{i}/{len(files)}] {f.name}: методы разошлись — взят вариант «{r['method']}»")
            if q is None and (args.manual or args.review):
                q = manual_corners(img, f.name)
            if q is None:
                skipped.append(f.name)
                print(f"  [{i}/{len(files)}] {f.name}: слайд не найден — пропуск")
                continue
            if args.debug:
                dbg = img.copy()
                cv2.polylines(dbg, [q.astype(np.int32)], True, (0, 255, 0), 4)
                cv2.imencode(".jpg", dbg)[1].tofile(str(debug_dir / f.name))
            aspect = guess_aspect(q) if args.aspect == "auto" else ASPECTS[args.aspect]
            s = warp(img, q, aspect, args.width)
            slides.append(s)
            names.append(f.name)
            print(f"  [{i}/{len(files)}] {f.name}: ok")

    if not slides:
        sys.exit("Ни одного слайда не найдено")

    # дубли: соседние кадры одного и того же слайда — оставляем самый резкий
    if not args.keep_dupes:
        kept, kept_names = [slides[0]], [names[0]]
        for s, n in zip(slides[1:], names[1:]):
            if np.mean(dhash(s) != dhash(kept[-1])) < args.dupe_threshold:
                if sharpness(s) > sharpness(kept[-1]):
                    print(f"  дубль: {kept_names[-1]} заменён на {n}")
                    kept[-1], kept_names[-1] = s, n
                else:
                    print(f"  дубль: {n} (похож на {kept_names[-1]})")
            else:
                kept.append(s)
                kept_names.append(n)
        slides = kept

    # в одной презентации все слайды одного размера — приводим к самому частому
    sizes = [s.shape[:2] for s in slides]
    target = max(set(sizes), key=sizes.count)
    slides = [s if s.shape[:2] == target else cv2.resize(s, target[::-1], interpolation=cv2.INTER_AREA)
              for s in slides]
    if not args.no_enhance:
        slides = [enhance(s) for s in slides]

    outs = []
    if args.images:
        img_dir = Path(str(out_base) + "_slides")
        img_dir.mkdir(exist_ok=True)
        for i, sl in enumerate(slides, 1):
            cv2.imencode(".jpg", sl, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(img_dir / f"slide_{i:03d}.jpg"))
        outs.append(img_dir)
    if args.format in ("pdf", "both"):
        outs.append(out_base.with_suffix(".pdf"))
        save_pdf(slides, outs[-1])
    if args.format in ("pptx", "both"):
        outs.append(out_base.with_suffix(".pptx"))
        save_pptx(slides, outs[-1])

    print(f"\nСлайдов: {len(slides)}  (пропущено фото: {len(skipped)})")
    if skipped:
        print("  не распознаны:", ", ".join(skipped), "\n  → попробуй с флагом --manual")
    for o in outs:
        print("Готово:", o)


if __name__ == "__main__":
    main()
