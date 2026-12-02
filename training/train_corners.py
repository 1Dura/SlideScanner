"""
Обучение нейросети, которая находит 4 угла слайда на фото.

    python training/train_corners.py --cv        # честная проверка: каждая лекция по очереди убирается из обучения
    python training/train_corners.py    # обучить на всём датасете и сохранить slidescanner/models/slide_corners.onnx

Нужно: pip install -r training/requirements.txt  (+ видеокарта NVIDIA желательна, на CPU в разы медленнее)
Данные: папка датасета приложения (меню ⋯ → «Открыть папку датасета»), см. slidescanner/dataset.py
"""
import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slidescanner import core  # noqa: E402
from slidescanner import dataset as ds  # noqa: E402
from slidescanner import nn as cm  # noqa: E402

S, STRIDE = cm.INPUT, cm.STRIDE
HM = S // STRIDE
PRELOAD_MAX = 1024  # фото держим в памяти уменьшенными до этой стороны


# ======================================================================= данные

def lecture_key(name):
    """Telegram-экспорт: photo_N_<дата>_<время>.jpg — одна выгрузка ≈ одна лекция."""
    m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})", name)
    return m.group(1) if m else "other"


def load_dataset(root):
    items = []
    for p in sorted((root / "labels").glob("*.json")):
        lab = json.loads(p.read_text(encoding="utf-8"))
        img = cv2.imdecode(np.fromfile(str(root / lab["image"]), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        s = min(1.0, PRELOAD_MAX / max(h, w))
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        # разметка — в пикселях исходного фото; пересчитаем в загруженный размер
        sx, sy = img.shape[1] / lab["width"], img.shape[0] / lab["height"]
        corners = np.array(lab["corners"], np.float64) * [sx, sy]
        auto = None if lab["auto_corners"] is None else np.array(lab["auto_corners"]) * [sx, sy]
        items.append(dict(img=img, corners=corners, auto=auto, group=lecture_key(lab["original_name"]),
                          name=lab["original_name"], source=lab["source"]))
    return items


def random_homography(w, h, corners, rng):
    """Фото → квадрат S×S: вписать + случайный зум/сдвиг/поворот/перспектива.
    Подбираем так, чтобы все 4 угла слайда остались в кадре."""
    base = cm.letterbox_matrix(w, h)
    for _ in range(20):
        z = rng.uniform(0.8, 1.35)
        ang = math.radians(rng.uniform(-8, 8))
        cx, cy = S / 2 + rng.uniform(-0.12, 0.12) * S, S / 2 + rng.uniform(-0.12, 0.12) * S
        c, s = math.cos(ang) * z, math.sin(ang) * z
        A = np.array([[c, -s, cx - c * S / 2 + s * S / 2],
                      [s, c, cy - s * S / 2 - c * S / 2], [0, 0, 1]])
        src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
        dst = (src + rng.uniform(-0.05, 0.05, (4, 2)) * S).astype(np.float32)
        P = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        H = P @ A @ base
        q = cm.apply_h(H, corners)
        if (q >= 2).all() and (q <= S - 3).all():
            return H
    return base


def photometric(img, rng):
    img = img.astype(np.float32)
    if rng.random() < 0.8:  # цвет: фиолетовые/синие/белые слайды, разный баланс белого
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-18, 18)) % 180
        hsv[..., 1] *= rng.uniform(0.5, 1.4)
        hsv[..., 2] *= rng.uniform(0.6, 1.3)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if rng.random() < 0.5:
        m = img.mean()
        img = (img - m) * rng.uniform(0.7, 1.3) + m + rng.uniform(-25, 25)
    if rng.random() < 0.3:
        img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.7, 1.5)
    if rng.random() < 0.1:
        g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        img = np.repeat(g[..., None], 3, 2).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.8))
    if rng.random() < 0.3:
        noise = rng.normal(0, rng.uniform(2, 8), img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(30, 80))])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def occluders(img, rng):
    """Тёмные «головы и плечи» снизу — люди перед экраном."""
    if rng.random() < 0.35:
        for _ in range(rng.integers(1, 3)):
            cx = int(rng.uniform(0, S))
            cy = int(rng.uniform(0.55, 1.0) * S)
            ax, ay = int(rng.uniform(0.05, 0.18) * S), int(rng.uniform(0.08, 0.3) * S)
            col = tuple(int(v) for v in rng.uniform(10, 120, 3))
            cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, col, -1)
            cv2.circle(img, (cx, cy - ay), int(ax * 0.6), col, -1)
    return img


class CornerData(torch.utils.data.Dataset):
    def __init__(self, items, train, seed=0, repeats=1):
        self.items, self.train, self.seed, self.repeats = items, train, seed, repeats

    def __len__(self):
        return len(self.items) * self.repeats

    def __getitem__(self, i):
        it = self.items[i % len(self.items)]
        img, corners = it["img"], it["corners"]
        h, w = img.shape[:2]
        if self.train:
            rng = np.random.default_rng((self.seed, i, int(time.time_ns() % 1_000_000_007)))
            H = random_homography(w, h, corners, rng)
            border = (cv2.BORDER_REFLECT_101 if rng.random() < 0.5 else cv2.BORDER_CONSTANT)
            fill = tuple(int(v) for v in rng.uniform(0, 255, 3))
            x = cv2.warpPerspective(img, H, (S, S), flags=cv2.INTER_LINEAR, borderMode=border,
                                    borderValue=fill)
            q = cm.apply_h(H, corners)
            x = occluders(photometric(x, rng), rng)
            if rng.random() < 0.5:  # зеркало: левые и правые углы меняются местами
                x = x[:, ::-1].copy()
                q = q[[1, 0, 3, 2]].copy()
                q[:, 0] = S - q[:, 0]
        else:
            H = cm.letterbox_matrix(w, h)
            x = cv2.warpAffine(img, H[:2], (S, S), flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
            q = cm.apply_h(H, corners)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(q.astype(np.float32))


# ======================================================================= модель

class CornerNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        C = 128
        self.lat = nn.ModuleList([nn.Conv2d(c, C, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.BatchNorm2d(C), nn.ReLU(inplace=True),
                                    nn.Conv2d(C, C, 3, padding=1), nn.BatchNorm2d(C), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(C, 4, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: RGB 0..1, (B,3,S,S) → логиты (B,4,S/4,S/4)
        x = (x - self.mean) / self.std
        c1 = self.l1(self.stem(x))
        c2 = self.l2(c1)
        c3 = self.l3(c2)
        c4 = self.l4(c3)
        p = self.lat[3](c4)
        for lat, c in ((self.lat[2], c3), (self.lat[1], c2), (self.lat[0], c1)):
            p = F.interpolate(p, scale_factor=2.0, mode="bilinear", align_corners=False) + lat(c)
        return self.head(self.smooth(p))


GRID = None


def soft_argmax(logits):
    """Ожидаемая координата по softmax-распределению (в пикселях входа). Дифференцируемо."""
    global GRID
    B, K, h, w = logits.shape
    if GRID is None or GRID[0].shape[-1] != w * h or GRID[0].device != logits.device:
        ys, xs = torch.meshgrid(torch.arange(h, device=logits.device), torch.arange(w, device=logits.device),
                                indexing="ij")
        GRID = ((xs.flatten().float() + 0.5) * STRIDE, (ys.flatten().float() + 0.5) * STRIDE)
    p = logits.flatten(2).softmax(-1)
    return torch.stack([(p * GRID[0]).sum(-1), (p * GRID[1]).sum(-1)], -1), p


def gaussian_targets(q, h, w, sigma=1.5):
    ys, xs = torch.meshgrid(torch.arange(h, device=q.device), torch.arange(w, device=q.device), indexing="ij")
    xs, ys = xs.float() + 0.5, ys.float() + 0.5
    u, v = q[..., 0] / STRIDE, q[..., 1] / STRIDE  # (B,4)
    g = torch.exp(-((xs - u[..., None, None]) ** 2 + (ys - v[..., None, None]) ** 2) / (2 * sigma ** 2))
    g = g.flatten(2)
    return g / g.sum(-1, keepdim=True).clamp_min(1e-12)


def loss_fn(logits, q):
    """DSNT: L1 по координатам + JS-дивергенция к гауссиане (держит карту «острой»)."""
    pred, p = soft_argmax(logits)
    t = gaussian_targets(q, logits.shape[2], logits.shape[3])
    m = 0.5 * (p + t)
    js = 0.5 * ((p * (p.clamp_min(1e-12) / m.clamp_min(1e-12)).log()).sum(-1) +
                (t * (t.clamp_min(1e-12) / m.clamp_min(1e-12)).log()).sum(-1))
    l1 = (pred - q).abs().mean() / STRIDE
    return l1 + js.mean(), l1.item()


# ======================================================================= обучение / оценка

def train(items, epochs, device, log=print, seed=0):
    torch.manual_seed(seed)
    model = CornerNet().to(device)
    data = CornerData(items, train=True, seed=seed, repeats=2)
    dl = torch.utils.data.DataLoader(data, batch_size=16, shuffle=True, num_workers=6,
                                     persistent_workers=True, drop_last=True, pin_memory=True)
    backbone = [p for n, p in model.named_parameters() if n.startswith(("stem", "l1", "l2", "l3", "l4"))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("stem", "l1", "l2", "l3", "l4"))]
    opt = torch.optim.AdamW([{"params": backbone, "lr": 3e-4}, {"params": rest, "lr": 1e-3}], weight_decay=1e-4)
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-4, 1e-3], total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot = n = 0
        for x, q in dl:
            x, q = x.to(device, non_blocking=True), q.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x)
            loss, l1 = loss_fn(logits.float(), q)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += l1 * len(x)
            n += len(x)
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"  эпоха {ep + 1:3d}/{epochs}  ошибка угла ≈ {tot / n * STRIDE:5.1f} px (вход {S})"
                f"  [{time.time() - t0:4.0f} c]")
    return model


@torch.no_grad()
def predict(model, items, device):
    """Предсказания в пикселях загруженных фото (тот же путь, что и при инференсе в приложении)."""
    model.eval()
    out = []
    for it in items:
        x, _ = CornerData([it], train=False)[0]
        logits = model(x[None].to(device))[0].float().cpu().numpy()
        pts, conf = cm.decode_heatmaps(logits)
        H = cm.letterbox_matrix(it["img"].shape[1], it["img"].shape[0])
        out.append((cm.apply_h(np.linalg.inv(H), pts), float(conf.min())))
    return out


def corner_error(pred, gt, img):
    """Максимальная ошибка угла в % от диагонали фото."""
    if pred is None:
        return 100.0
    return float(np.abs(np.asarray(pred) - gt).max() / math.hypot(*img.shape[:2]) * 100)


def classic(it):
    return core.detect_slide(it["img"])


def summarize(errs):
    e = np.array(errs)
    return (f"медиана {np.median(e):4.2f}%  ·  точно (<1%) {np.mean(e < 1) * 100:3.0f}%  ·  "
            f"годно (<2%) {np.mean(e < 2) * 100:3.0f}%  ·  промах (>5%) {np.mean(e > 5) * 100:3.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ds.default_root())
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--cv", action="store_true", help="кросс-валидация по лекциям вместо финального обучения")
    ap.add_argument("--out", type=Path, default=cm.MODEL_PATH)
    ap.add_argument("--dump", type=Path, help="(--cv) сохранить все предсказания в JSON для анализа")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = load_dataset(args.data)
    groups = defaultdict(list)
    for it in items:
        groups[it["group"]].append(it)
    print(f"Датасет: {len(items)} фото, лекций: {len(groups)}, устройство: {device}")

    if args.cv:
        # проверяем только на «настоящих» фото экрана (где слайд не занимает весь кадр):
        # на готовых обрезках задача тривиальна и только завысила бы цифры
        def is_photo(it):
            q, (h, w) = it["corners"], it["img"].shape[:2]
            return np.abs(q - [[0, 0], [w, 0], [w, h], [0, h]]).max() > 0.03 * max(w, h)

        all_nn, all_cl, records = [], [], []
        for g, test in sorted(groups.items()):
            test = [it for it in test if is_photo(it)]
            if len(test) < 5:
                continue
            tr = [it for it in items if it["group"] != g]
            print(f"\n▶ Лекция {g}: обучение на {len(tr)}, проверка на {len(test)} (их сеть не видела)")
            model = train(tr, args.epochs, device)
            nn_err, cl_err = [], []
            for (p, conf), it in zip(predict(model, test, device), test):
                cq, cs = core.detect_slide(it["img"], return_score=True)
                nn_err.append(corner_error(p, it["corners"], it["img"]))
                cl_err.append(corner_error(cq, it["corners"], it["img"]))
                h, w = it["img"].shape[:2]
                records.append(dict(group=g, name=it["name"], w=w, h=h, gt=it["corners"].tolist(),
                                    nn=np.asarray(p).tolist(), nn_conf=conf,
                                    cl=None if cq is None else np.asarray(cq).tolist(), cl_score=cs,
                                    nn_err=nn_err[-1], cl_err=cl_err[-1]))
            if args.dump:
                args.dump.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            print(f"  нейросеть: {summarize(nn_err)}")
            print(f"  классика:  {summarize(cl_err)}")
            all_nn += nn_err
            all_cl += cl_err
        print(f"\n=== ИТОГО по {len(all_nn)} фото из непросмотренных лекций ===")
        print(f"  нейросеть: {summarize(all_nn)}")
        print(f"  классика:  {summarize(all_cl)}")
        print(f"  лучшее из двух (по ошибке, верхняя граница): {summarize(np.minimum(all_nn, all_cl))}")
        return

    model = train(items, args.epochs, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, S, S), str(args.out), input_names=["image"],
                      output_names=["heatmaps"], opset_version=13, dynamo=False)
    torch.save(model.state_dict(), args.out.with_suffix(".pt"))
    print(f"Сохранено: {args.out}")


if __name__ == "__main__":
    main()
