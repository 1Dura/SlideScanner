"""
Slides — GUI для slides2deck: фото слайдов → ровная презентация (PDF / PPTX).

Запуск:  python slides_gui.py  [папка | фото | архив.zip]
Зависимости: pip install PySide6 opencv-python numpy pillow python-pptx
"""
import os
import subprocess
import sys
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QAction, QBrush, QColor, QIcon, QKeySequence, QPainter, QPainterPath,
                           QPen, QPixmap, QImage, QPolygonF, QShortcut)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFrame,
                               QGraphicsEllipseItem, QGraphicsItem, QGraphicsPathItem,
                               QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSplitter,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget, QAbstractItemView)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slides2deck as core  # noqa: E402
import dataset  # noqa: E402

from PySide6.QtCore import QSettings  # noqa: E402

DATASET_DIR = Path(__file__).resolve().parent / "dataset"

ACCENT = "#8b6cff"
STATUS = {  # цвет точки, подпись
    "auto": ("#3ddc97", "найден автоматически"),
    "manual": ("#5aa9ff", "размечен вручную"),
    "missing": ("#ff5d73", "не найден — растяни углы"),
    "dupe": ("#8a8797", "похоже на дубль"),
    "check": ("#ffc24b", "методы разошлись — проверь"),
}
METHOD_NAME = {"classic": "классика", "nn": "нейросеть"}
THUMB_W = 176
PREVIEW_W = 960
EDIT_MAX = 1600  # фото в редакторе показываем уменьшенным — быстро и достаточно точно


# ======================================================================= утилиты

def to_pixmap(bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def aspect_for(quad, setting):
    return core.guess_aspect(quad) if setting == "auto" else core.ASPECTS[setting]


def default_quad(img):
    h, w = img.shape[:2]
    return np.array([[w * .15, h * .25], [w * .85, h * .25], [w * .85, h * .6], [w * .15, h * .6]],
                    np.float32)


@dataclass
class Slide:
    path: Path
    quad: np.ndarray | None = None
    auto_quad: np.ndarray | None = None
    status: str = "auto"
    include: bool = True
    thumb: QPixmap | None = None
    hash: np.ndarray | None = None
    sharp: float = 0.0
    cands: dict = field(default_factory=dict)   # {"classic": углы|None, "nn": углы|None}
    method: str | None = None                   # чей вариант сейчас
    auto_method: str | None = None              # чей вариант был выбран автоматически
    agree: bool | None = None                   # совпали ли методы
    extra: dict = field(default_factory=dict)


class ImageCache:
    def __init__(self, size=6):
        self.size, self.d = size, OrderedDict()

    def get(self, path):
        if path in self.d:
            self.d.move_to_end(path)
            return self.d[path]
        img = core.load_image(path)
        self.d[path] = img
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return img


# ======================================================================= фоновые задачи

class ScanWorker(QThread):
    found = Signal(int, object, object, object, float)  # idx, результат find_slide, thumb, hash, резкость

    def __init__(self, jobs, aspect, prefer):
        super().__init__()
        self.jobs, self.aspect, self.prefer, self.stop = jobs, aspect, prefer, False

    def run(self):
        for idx, path in self.jobs:
            if self.stop:
                return
            try:
                img = core.load_image(path)
                res = core.find_slide(img, prefer=self.prefer)
            except Exception:
                img, res = None, dict(quad=None, method=None, agree=None, cands={})
            q = res["quad"]
            if q is None:
                thumb = cv2.resize(img, (THUMB_W, int(THUMB_W * img.shape[0] / img.shape[1]))) \
                    if img is not None else np.zeros((132, THUMB_W, 3), np.uint8)
                self.found.emit(idx, res, thumb, None, 0.0)
                continue
            mid = core.warp(img, q, aspect_for(q, self.aspect), 640)
            thumb = cv2.resize(mid, (THUMB_W, int(THUMB_W * mid.shape[0] / mid.shape[1])),
                               interpolation=cv2.INTER_AREA)
            self.found.emit(idx, res, thumb, core.dhash(mid), core.sharpness(mid))


class ExportWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(list, str)  # файлы, заметка о датасете
    failed = Signal(str)

    def __init__(self, items, opts):
        super().__init__()
        self.items, self.opts = items, opts  # items: list[dict(path, quad, auto_quad, status)]

    def run(self):
        try:
            o, n = self.opts, len(self.items)
            slides = []
            for i, it in enumerate(self.items, 1):
                self.progress.emit(i, n * 2, f"Выравниваю {i}/{n}")
                img = core.load_image(it["path"])
                it["height"], it["width"] = img.shape[:2]
                q = it["quad"]
                slides.append(core.warp(img, q, aspect_for(q, o["aspect"]), o["width"]))
            sizes = [s.shape[:2] for s in slides]
            target = max(set(sizes), key=sizes.count)
            slides = [s if s.shape[:2] == target else
                      cv2.resize(s, target[::-1], interpolation=cv2.INTER_AREA) for s in slides]
            if o["enhance"]:
                for i in range(n):
                    self.progress.emit(n + i + 1, n * 2, f"Улучшаю {i + 1}/{n}")
                    slides[i] = core.enhance(slides[i])
            self.progress.emit(n * 2, n * 2, "Сохраняю…")
            outs = []
            base = o["base"]
            if o["format"] in ("pdf", "both"):
                outs.append(base.with_suffix(".pdf"))
                core.save_pdf(slides, outs[-1])
            if o["format"] in ("pptx", "both"):
                outs.append(base.with_suffix(".pptx"))
                core.save_pptx(slides, outs[-1])
            note = ""
            if o.get("dataset"):
                # датасет — бонус: если с ним что-то не так, презентация всё равно сохранена
                try:
                    new, upd = dataset.save_examples(o["dataset"], (
                        dict(path=it["path"], corners=it["quad"], auto_corners=it["auto_quad"],
                             status=it["status"], width=it["width"], height=it["height"])
                        for it in self.items))
                    note = f"В датасет: +{new} новых, {upd} обновлено (всего {dataset.count(o['dataset'])})."
                except Exception as e:
                    note = f"Датасет не сохранился: {type(e).__name__}: {e}"
            self.done.emit(outs, note)
        except Exception as e:  # покажем пользователю, а не уроним приложение
            self.failed.emit(f"{type(e).__name__}: {e}")


# ======================================================================= редактор углов

class Handle(QGraphicsEllipseItem):
    R = 9

    def __init__(self, editor, i):
        super().__init__(-self.R, -self.R, 2 * self.R, 2 * self.R)
        self.editor, self.i = editor, i
        self.setBrush(QColor(ACCENT))
        self.setPen(QPen(QColor("white"), 2))
        self.setZValue(10)
        self.setCursor(Qt.SizeAllCursor)
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemSendsGeometryChanges |
                      QGraphicsItem.ItemIgnoresTransformations)
        self.setAcceptHoverEvents(True)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange and self.editor.bounds is not None:
            b = self.editor.bounds
            return QPointF(min(max(value.x(), b.left()), b.right()),
                           min(max(value.y(), b.top()), b.bottom()))
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.editor.handle_moved(self)
        return super().itemChange(change, value)

    def hoverEnterEvent(self, e):
        self.setBrush(QColor("white"))
        super().hoverEnterEvent(e)

    def hoverLeaveEvent(self, e):
        self.setBrush(QColor(ACCENT))
        super().hoverLeaveEvent(e)

    def mousePressEvent(self, e):
        self.editor.dragging = self
        self.editor.update_loupe(self)
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        self.editor.dragging = None
        self.editor.loupe.hide()
        self.editor.editingFinished.emit()


class SlideEditor(QGraphicsView):
    quadChanged = Signal(object)    # во время перетаскивания
    editingFinished = Signal()      # отпустили угол

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#0f0e13"))
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pix = self.shade = self.outline = None
        self.handles, self.bounds, self.scale_k, self.disp = [], None, 1.0, None
        self.dragging, self.zoomed, self._silent = None, False, False

        self.loupe = QLabel(self.viewport())
        self.loupe.setFixedSize(170, 170)
        self.loupe.setStyleSheet(f"border: 2px solid {ACCENT}; border-radius: 85px; background:#000;")
        self.loupe.hide()

        self.hint = QLabel("Тяни углы мышкой  ·  колесо — зум  ·  двойной клик — вписать", self.viewport())
        self.hint.setStyleSheet("color:#9a97a8; background:rgba(15,14,19,180); padding:4px 10px;"
                                "border-radius:10px; font-size:11px;")
        self.hint.adjustSize()

    # ---- данные
    def set_image(self, img, quad):
        sc = self.scene()
        sc.clear()
        self.handles = []
        h, w = img.shape[:2]
        self.scale_k = min(1.0, EDIT_MAX / max(h, w))
        self.disp = cv2.resize(img, (int(w * self.scale_k), int(h * self.scale_k)),
                               interpolation=cv2.INTER_AREA) if self.scale_k < 1 else img
        self.pix = QGraphicsPixmapItem(to_pixmap(self.disp))
        self.pix.setTransformationMode(Qt.SmoothTransformation)
        sc.addItem(self.pix)
        self.bounds = QRectF(0, 0, self.disp.shape[1] - 1, self.disp.shape[0] - 1)
        sc.setSceneRect(self.bounds.adjusted(-40, -40, 40, 40))

        self.shade = QGraphicsPathItem()
        self.shade.setBrush(QColor(0, 0, 0, 140))
        self.shade.setPen(Qt.NoPen)
        sc.addItem(self.shade)
        self.outline = QGraphicsPathItem()
        pen = QPen(QColor(ACCENT), 2)
        pen.setCosmetic(True)
        self.outline.setPen(pen)
        sc.addItem(self.outline)

        self._silent = True
        for i, p in enumerate(quad * self.scale_k):
            hd = Handle(self, i)
            sc.addItem(hd)
            hd.setPos(QPointF(*p))
            self.handles.append(hd)
        self._silent = False
        self.redraw()
        self.zoomed = False
        self.fit()

    def quad(self):
        return np.array([[h.pos().x(), h.pos().y()] for h in self.handles], np.float32) / self.scale_k

    # ---- отрисовка
    def redraw(self):
        if not self.handles:
            return
        poly = QPolygonF([h.pos() for h in self.handles])
        outer = QPainterPath()
        outer.addRect(self.bounds)
        inner = QPainterPath()
        inner.addPolygon(poly)
        inner.closeSubpath()
        self.shade.setPath(outer.subtracted(inner))
        self.outline.setPath(inner)

    def handle_moved(self, hd):
        if self._silent:
            return
        self.redraw()
        if self.dragging is hd:
            self.update_loupe(hd)
        self.quadChanged.emit(self.quad())

    def update_loupe(self, hd):
        if self.disp is None:
            return
        x, y, r, z = int(hd.pos().x()), int(hd.pos().y()), 40, 170
        pad = cv2.copyMakeBorder(self.disp, r, r, r, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        crop = cv2.resize(pad[y:y + 2 * r, x:x + 2 * r], (z, z), interpolation=cv2.INTER_CUBIC)
        # нарисуем стороны четырёхугольника, примыкающие к углу
        q = np.array([[h.pos().x(), h.pos().y()] for h in self.handles])
        k = z / (2 * r)
        for j in (hd.i - 1, (hd.i + 1) % 4):
            a = (q[hd.i] - q[hd.i] + r) * k
            b = (q[j] - q[hd.i] + r) * k
            cv2.line(crop, tuple(a.astype(int)), tuple(b.astype(int)), (255, 108, 139), 1, cv2.LINE_AA)
        cv2.drawMarker(crop, (z // 2, z // 2), (255, 255, 255), cv2.MARKER_CROSS, 22, 1)
        pm = to_pixmap(crop)
        rounded = QPixmap(z, z)
        rounded.fill(Qt.transparent)
        p = QPainter(rounded)
        p.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addEllipse(0, 0, z, z)
        p.setClipPath(path)
        p.drawPixmap(0, 0, pm)
        p.end()
        self.loupe.setPixmap(rounded)
        # лупа — в углу, противоположном перетаскиваемой точке
        vp = self.mapFromScene(hd.pos())
        W, H = self.viewport().width(), self.viewport().height()
        lx = 12 if vp.x() > W / 2 else W - z - 12
        ly = 12 if vp.y() > H / 2 else H - z - 12
        self.loupe.move(lx, ly)
        self.loupe.show()

    # ---- зум
    def fit(self):
        if self.pix:
            self.fitInView(self.bounds.adjusted(-20, -20, 20, 20), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        if not self.pix:
            return
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)
        self.zoomed = True

    def mouseDoubleClickEvent(self, e):
        self.zoomed = False
        self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self.zoomed:
            self.fit()
        self.hint.move(10, self.viewport().height() - self.hint.height() - 10)


# ======================================================================= превью

class Preview(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.src = None

    def set_image(self, bgr):
        self.src = to_pixmap(bgr) if bgr is not None else None
        self._fit()

    def _fit(self):
        if self.src is None:
            self.clear()
            return
        self.setPixmap(self.src.scaled(self.size() - QSize(4, 4), Qt.KeepAspectRatio,
                                       Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class DropZone(QFrame):
    def __init__(self, on_files, on_folder, on_zip):
        super().__init__()
        self.setObjectName("drop")
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(14)
        icon = QLabel("▣")
        icon.setStyleSheet(f"font-size:64px; color:{ACCENT};")
        icon.setAlignment(Qt.AlignCenter)
        t = QLabel("Перетащи сюда фото, папку или .zip")
        t.setStyleSheet("font-size:22px; font-weight:600;")
        t.setAlignment(Qt.AlignCenter)
        s = QLabel("Слайды найдутся сами — останется проверить и нажать «Экспорт»")
        s.setStyleSheet("color:#9a97a8; font-size:13px;")
        s.setAlignment(Qt.AlignCenter)
        row = QHBoxLayout()
        row.setAlignment(Qt.AlignCenter)
        for text, fn in (("Выбрать фото", on_files), ("Папку", on_folder), ("ZIP-архив", on_zip)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addWidget(icon)
        lay.addWidget(t)
        lay.addWidget(s)
        lay.addSpacing(6)
        lay.addLayout(row)


# ======================================================================= главное окно

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Slides — фото в презентацию")
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self.slides: list[Slide] = []
        self.cache = ImageCache()
        self.tmpdirs = []
        self.scan = self.export = None
        self.pending = 0
        self.source_name = "lecture"
        self.cur: Slide | None = None

        self._build_toolbar()
        self.stack = QStackedWidget()
        self.stack.addWidget(DropZone(self.open_files, self.open_folder, self.open_zip))
        self.stack.addWidget(self._build_workspace())
        self.setCentralWidget(self.stack)

        self.status_lbl = QLabel()
        self.prog = QProgressBar()
        self.prog.setFixedWidth(260)
        self.prog.setTextVisible(False)
        self.prog.hide()
        self.statusBar().addWidget(self.status_lbl, 1)
        self.statusBar().addPermanentWidget(self.prog)

        self.preview_timer = QTimer(self, singleShot=True, interval=60)
        self.preview_timer.timeout.connect(lambda: self.update_preview(final=False))

        QShortcut(QKeySequence("Space"), self, self.toggle_current)
        QShortcut(QKeySequence("Delete"), self, self.toggle_current)
        QShortcut(QKeySequence("R"), self, self.reset_auto)
        QShortcut(QKeySequence("N"), self, self.switch_variant)
        QShortcut(QKeySequence("Ctrl+O"), self, self.open_files)
        QShortcut(QKeySequence("Ctrl+E"), self, self.do_export)
        QShortcut(QKeySequence("Ctrl+N"), self, self.clear_all)
        self.update_status()

    # ---------------------------------------------------------------- UI
    def _build_toolbar(self):
        bar = QWidget(objectName="topbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)

        title = QLabel("Slides")
        title.setStyleSheet("font-size:17px; font-weight:700; letter-spacing:0.5px;")
        lay.addWidget(title)
        lay.addSpacing(12)

        open_btn = QToolButton(text="＋  Добавить")
        open_btn.setPopupMode(QToolButton.InstantPopup)
        m = QMenu(open_btn)
        m.addAction("Фото…", self.open_files)
        m.addAction("Папку…", self.open_folder)
        m.addAction("ZIP-архив…", self.open_zip)
        open_btn.setMenu(m)
        lay.addWidget(open_btn)

        self.clear_btn = QPushButton("Очистить")
        self.clear_btn.setObjectName("ghost")
        self.clear_btn.setToolTip("Убрать все фото и начать заново  (Ctrl+N)")
        self.clear_btn.clicked.connect(self.clear_all)
        lay.addWidget(self.clear_btn)

        # «⋯» — редкие настройки, чтобы не захламлять шапку
        self.settings = QSettings("Slides", "Slides")
        more = QToolButton(text="⋯")
        more.setToolTip("Ещё")
        more.setPopupMode(QToolButton.InstantPopup)
        mm = QMenu(more)
        self.ds_action = mm.addAction("Собирать датасет при экспорте")
        self.ds_action.setCheckable(True)
        self.ds_action.setChecked(self.settings.value("collect_dataset", True, type=bool))
        self.ds_action.toggled.connect(lambda v: self.settings.setValue("collect_dataset", v))
        self.ds_count_action = mm.addAction("")
        self.ds_count_action.setEnabled(False)
        mm.addAction("Открыть папку датасета", self.open_dataset_dir)
        mm.addSeparator()
        self.nn_action = mm.addAction("При разногласии брать вариант нейросети")
        self.nn_action.setCheckable(True)
        self.nn_action.setChecked(self.settings.value("prefer_nn", False, type=bool))
        self.nn_action.toggled.connect(self.on_prefer_changed)
        import corner_model
        if not corner_model.MODEL_PATH.exists():
            self.nn_action.setEnabled(False)
            self.nn_action.setText("Нейросеть: модель не найдена (models/slide_corners.onnx)")
        mm.aboutToShow.connect(lambda: self.ds_count_action.setText(
            f"Собрано примеров: {dataset.count(DATASET_DIR)}"))
        more.setMenu(mm)
        lay.addWidget(more)
        lay.addStretch(1)

        lay.addWidget(QLabel("Пропорции"))
        self.aspect_cb = QComboBox()
        for label, val in (("Авто", "auto"), ("4:3", "4:3"), ("16:9", "16:9"), ("16:10", "16:10")):
            self.aspect_cb.addItem(label, val)
        self.aspect_cb.currentIndexChanged.connect(lambda: self.update_preview(final=True))
        lay.addWidget(self.aspect_cb)

        self.enhance_cb = QCheckBox("Улучшить чёткость")
        self.enhance_cb.setChecked(True)
        self.enhance_cb.toggled.connect(lambda: self.update_preview(final=True))
        lay.addWidget(self.enhance_cb)
        lay.addSpacing(8)

        lay.addWidget(QLabel("Формат"))
        self.fmt_cb = QComboBox()
        for label, val in (("PDF", "pdf"), ("PowerPoint", "pptx"), ("PDF + PowerPoint", "both")):
            self.fmt_cb.addItem(label, val)
        lay.addWidget(self.fmt_cb)

        self.export_btn = QPushButton("Экспорт")
        self.export_btn.setObjectName("primary")
        self.export_btn.clicked.connect(self.do_export)
        lay.addWidget(self.export_btn)

        self.addToolBar(Qt.TopToolBarArea, self._wrap_toolbar(bar))

    def _wrap_toolbar(self, w):
        from PySide6.QtWidgets import QToolBar
        tb = QToolBar()
        tb.setMovable(False)
        tb.addWidget(w)
        w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        return tb

    def _build_workspace(self):
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(1)

        # лента слайдов
        left = QWidget(objectName="panel")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 10, 8, 8)
        cap = QLabel("СЛАЙДЫ  ·  перетаскивай для порядка")
        cap.setObjectName("caption")
        ll.addWidget(cap)
        self.list = QListWidget()
        self.list.setIconSize(QSize(THUMB_W, int(THUMB_W * 0.75)))
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.setSpacing(3)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list.currentItemChanged.connect(self.on_select)
        self.list.itemChanged.connect(self.on_item_changed)
        self.list.model().rowsMoved.connect(lambda *_: self.relabel())
        ll.addWidget(self.list)
        split.addWidget(left)

        # редактор
        self.editor = SlideEditor()
        self.editor.quadChanged.connect(self.on_quad_dragged)
        self.editor.editingFinished.connect(self.on_quad_done)
        split.addWidget(self.editor)

        # превью + инфо
        right = QWidget(objectName="panel")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 10, 12, 12)
        rl.setSpacing(10)
        cap2 = QLabel("РЕЗУЛЬТАТ")
        cap2.setObjectName("caption")
        rl.addWidget(cap2)
        self.preview = Preview()
        self.preview.setObjectName("preview")
        rl.addWidget(self.preview, 3)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.RichText)
        rl.addWidget(self.info)
        row = QHBoxLayout()
        self.reset_btn = QPushButton("Авто-углы  (R)")
        self.reset_btn.clicked.connect(self.reset_auto)
        self.incl_btn = QPushButton()
        self.incl_btn.clicked.connect(self.toggle_current)
        row.addWidget(self.reset_btn)
        row.addWidget(self.incl_btn)
        rl.addLayout(row)
        self.variant_btn = QPushButton()
        self.variant_btn.clicked.connect(self.switch_variant)
        rl.addWidget(self.variant_btn)
        keys = QLabel("↑ ↓ — листать   ·   Пробел — включить/исключить   ·   N — другой вариант   ·   "
                      "Ctrl+E — экспорт")
        keys.setStyleSheet("color:#6f6c7c; font-size:11px;")
        keys.setWordWrap(True)
        rl.addWidget(keys)
        rl.addStretch(1)
        split.addWidget(right)

        split.setSizes([230, 760, 450])
        split.setStretchFactor(1, 1)
        return split

    # ---------------------------------------------------------------- загрузка
    def open_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Фото слайдов", "",
                                             "Изображения (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)")
        if fs:
            self.add_paths([Path(f) for f in fs])

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Папка с фото")
        if d:
            self.add_paths([Path(d)])

    def open_zip(self):
        f, _ = QFileDialog.getOpenFileName(self, "Архив с фото", "", "ZIP (*.zip)")
        if f:
            self.add_paths([Path(f)])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])

    def add_paths(self, paths):
        files = []
        for p in paths:
            if p.is_dir() or p.suffix.lower() == ".zip":
                tmp = tempfile.TemporaryDirectory()
                self.tmpdirs.append(tmp)
                files += core.collect_images(p, "name", Path(tmp.name))
            elif p.suffix.lower() in core.IMG_EXT:
                files.append(p)
        if not files:
            QMessageBox.information(self, "Slides", "Картинок не нашлось.")
            return
        if not self.slides:
            src = paths[0]
            self.source_name = src.stem if src.is_file() and len(paths) == 1 and src.suffix == ".zip" \
                else (src.name if src.is_dir() else src.parent.name)
        files.sort(key=core.natural_key) if all(p.is_file() for p in paths) else None

        start = len(self.slides)
        jobs = []
        self.list.blockSignals(True)
        for f in files:
            s = Slide(path=f, status="auto")
            self.slides.append(s)
            it = QListWidgetItem()
            it.setData(Qt.UserRole, len(self.slides) - 1)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            it.setIcon(self.placeholder_icon())
            it.setToolTip(f.name)
            it.setSizeHint(QSize(THUMB_W + 20, int(THUMB_W * 0.75) + 14))
            self.list.addItem(it)
            jobs.append((len(self.slides) - 1, f))
        self.list.blockSignals(False)
        self.relabel()
        self.stack.setCurrentIndex(1)
        if start == 0:
            self.list.setCurrentRow(0)
        self.start_scan(jobs)

    def start_scan(self, jobs):
        if self.scan and self.scan.isRunning():
            self.scan.stop = True
            self.scan.wait()
        self.pending = len(jobs)
        self.prog.setRange(0, len(jobs))
        self.prog.setValue(0)
        self.prog.show()
        self.scan = ScanWorker(jobs, self.aspect_cb.currentData(), self.prefer())
        self.scan.found.connect(self.on_found)
        self.scan.finished.connect(self.on_scan_done)
        self.scan.start()

    def on_found(self, idx, res, thumb, h, sharp):
        if self.sender() is not self.scan or idx >= len(self.slides):
            return  # запоздавший результат уже очищенного набора
        s = self.slides[idx]
        quad = res["quad"]
        s.auto_quad = None if quad is None else quad.copy()
        s.quad = None if quad is None else quad.copy()
        s.cands, s.method, s.auto_method, s.agree = res["cands"], res["method"], res["method"], res["agree"]
        s.hash, s.sharp = h, sharp
        s.thumb = to_pixmap(thumb)
        if quad is None:
            s.status, s.include = "missing", False
        elif s.agree is False:
            s.status = "check"
        self.prog.setValue(self.prog.value() + 1)
        self.refresh_item(idx)
        if self.cur is s:
            self.show_slide(s)
        self.update_status(scanning=True)

    def on_scan_done(self):
        if self.sender() is not self.scan:
            return
        self.prog.hide()
        self.mark_dupes()
        self.update_status()

    def mark_dupes(self, thr=0.12):
        prev = None
        for it in self.items():
            s = self.slides[it.data(Qt.UserRole)]
            if s.hash is None or not s.include:
                continue
            if prev is not None and np.mean(s.hash != prev.hash) < thr and prev.status != "dupe":
                worse = s if s.sharp <= prev.sharp else prev
                worse.status, worse.include = "dupe", False
                self.refresh_item(self.slides.index(worse))
                if worse is prev:
                    prev = s
                continue
            prev = s

    # ---------------------------------------------------------------- список
    def items(self):
        return [self.list.item(i) for i in range(self.list.count())]

    def item_for(self, idx):
        for it in self.items():
            if it.data(Qt.UserRole) == idx:
                return it

    def placeholder_icon(self):
        pm = QPixmap(THUMB_W, int(THUMB_W * 0.75))
        pm.fill(QColor("#26242e"))
        p = QPainter(pm)
        p.setPen(QColor("#6f6c7c"))
        p.drawText(pm.rect(), Qt.AlignCenter, "ищу слайд…")
        p.end()
        return QIcon(pm)

    def make_icon(self, s: Slide, num=None):
        W, H = THUMB_W, int(THUMB_W * 0.75)
        pm = QPixmap(W, H)
        pm.fill(QColor("#26242e"))
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        if s.thumb:
            t = s.thumb.scaled(W, H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            p.drawPixmap((W - t.width()) // 2, (H - t.height()) // 2, t)
        if not s.include:
            p.fillRect(pm.rect(), QColor(15, 14, 19, 170))
        color = STATUS[s.status][0]
        p.setPen(QPen(QColor("#17161c"), 2))
        p.setBrush(QColor(color))
        p.drawEllipse(W - 18, 6, 12, 12)
        if num is not None:  # номер слайда в презентации — бейджем в углу
            f = p.font()
            f.setPixelSize(12)
            f.setBold(True)
            p.setFont(f)
            text = str(num)
            bw = p.fontMetrics().horizontalAdvance(text) + 12
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(15, 14, 19, 210))
            p.drawRoundedRect(QRectF(5, H - 23, bw, 18), 6, 6)
            p.setPen(QColor("white"))
            p.drawText(QRectF(5, H - 23, bw, 18), Qt.AlignCenter, text)
        p.end()
        return QIcon(pm)

    def refresh_item(self, idx):
        it = self.item_for(idx)
        if not it:
            return
        s = self.slides[idx]
        self.list.blockSignals(True)
        it.setCheckState(Qt.Checked if s.include else Qt.Unchecked)
        self.list.blockSignals(False)
        self.relabel()

    def relabel(self):
        self.list.blockSignals(True)
        n = 0
        for it in self.items():
            s = self.slides[it.data(Qt.UserRole)]
            if s.thumb is None:
                continue
            n += s.include
            it.setIcon(self.make_icon(s, n if s.include else None))
        self.list.blockSignals(False)

    def on_item_changed(self, it):
        s = self.slides[it.data(Qt.UserRole)]
        want = it.checkState() == Qt.Checked
        if want == s.include:
            return
        if want and s.quad is None:  # нельзя включить слайд без углов — сначала разметка
            s.quad = default_quad(self.cache.get(s.path))
            s.status = "manual"
        s.include = want
        if want and s.status == "dupe":
            s.status = "auto"
        self.refresh_item(it.data(Qt.UserRole))
        if self.cur is s:
            self.show_slide(s)
        self.update_status()

    def toggle_current(self):
        it = self.list.currentItem()
        if it:
            it.setCheckState(Qt.Unchecked if it.checkState() == Qt.Checked else Qt.Checked)

    # ---------------------------------------------------------------- редактирование
    def on_select(self, it, _prev=None):
        if not it:
            return
        self.cur = self.slides[it.data(Qt.UserRole)]
        self.show_slide(self.cur)

    def show_slide(self, s: Slide):
        img = self.cache.get(s.path)
        self.editor.set_image(img, s.quad if s.quad is not None else default_quad(img))
        self.update_preview(final=True)
        self.update_info()

    def update_info(self):
        s = self.cur
        if not s:
            return
        color, text = STATUS[s.status]
        state = "в презентации" if s.include else "исключён"
        if s.agree is True:
            how = "классика и нейросеть нашли одно и то же"
        elif s.agree is False:
            how = f"сейчас вариант: <b>{METHOD_NAME.get(s.method, 'свой')}</b>"
        elif s.method:
            how = f"нашла {METHOD_NAME[s.method]}"
        else:
            how = ""
        self.info.setText(f"<b>{s.path.name}</b><br>"
                          f"<span style='color:{color}'>●</span> {text} &nbsp;·&nbsp; "
                          f"<span style='color:#9a97a8'>{state}</span>"
                          + (f"<br><span style='color:#9a97a8'>{how}</span>" if how else ""))
        other = self.other_variant(s)
        self.variant_btn.setVisible(other is not None)
        if other:
            self.variant_btn.setText(f"Вариант: {METHOD_NAME[other]}  (N)")
        self.incl_btn.setText("Исключить  (Пробел)" if s.include else "Включить  (Пробел)")
        self.reset_btn.setEnabled(s.auto_quad is not None)

    def on_quad_dragged(self, q):
        if self.cur is None:
            return
        self._drag_quad = q
        self.preview_timer.start()

    def on_quad_done(self):
        s = self.cur
        if s is None:
            return
        s.quad = self.editor.quad()
        s.status = "manual"
        s.include = True
        self.update_preview(final=True, refresh_thumb=True)
        self.refresh_item(self.slides.index(s))
        self.update_info()
        self.update_status()

    def prefer(self):
        return "nn" if self.nn_action.isChecked() and self.nn_action.isEnabled() else "classic"

    @staticmethod
    def other_variant(s):
        """Другой метод, если у него есть свой (заметно отличающийся) вариант углов."""
        if s.agree is not False:
            return None
        if s.method in ("classic", "nn"):
            o = "nn" if s.method == "classic" else "classic"
        else:  # углы правились руками — предложим вариант, который не выбран по умолчанию
            o = "nn" if s.auto_method == "classic" else "classic"
        return o if s.cands.get(o) is not None else None

    def apply_variant(self, s, method, as_default=False):
        s.quad, s.method = s.cands[method].copy(), method
        if as_default:  # смена приоритета в меню: это новый «автоматический» выбор
            s.auto_quad, s.auto_method, s.status = s.quad.copy(), method, "check"
        else:           # пользователь сам выбрал вариант — это подтверждённая правка
            s.status = "check" if method == s.auto_method else "manual"
        s.include = True

    def switch_variant(self):
        s = self.cur
        o = self.other_variant(s) if s else None
        if o is None:
            return
        self.apply_variant(s, o)
        self.show_slide(s)
        self.update_preview(final=True, refresh_thumb=True)
        self.refresh_item(self.slides.index(s))
        self.update_status()

    def on_prefer_changed(self, on):
        self.settings.setValue("prefer_nn", on)
        want = self.prefer()
        for s in self.slides:  # переключаем только то, что пользователь ещё не трогал
            if s.status == "check" and s.method != want and s.cands.get(want) is not None:
                self.apply_variant(s, want, as_default=True)
                img = self.cache.get(s.path)
                mid = core.warp(img, s.quad, aspect_for(s.quad, self.aspect_cb.currentData()), 640)
                s.thumb = to_pixmap(cv2.resize(mid, (THUMB_W, int(THUMB_W * mid.shape[0] / mid.shape[1])),
                                               interpolation=cv2.INTER_AREA))
        self.relabel()
        if self.cur:
            self.show_slide(self.cur)
        self.update_status()

    def reset_auto(self):
        s = self.cur
        if s is None or s.auto_quad is None:
            return
        s.quad, s.method, s.include = s.auto_quad.copy(), s.auto_method, True
        s.status = "check" if s.agree is False else "auto"
        self.show_slide(s)
        self.update_preview(final=True, refresh_thumb=True)
        self.refresh_item(self.slides.index(s))
        self.update_status()

    def update_preview(self, final=True, refresh_thumb=False):
        s = self.cur
        if s is None or not self.editor.handles:
            return
        q = self.editor.quad()
        img = self.cache.get(s.path)
        out = core.warp(img, q, aspect_for(q, self.aspect_cb.currentData()), PREVIEW_W)
        if final and self.enhance_cb.isChecked():
            out = core.enhance(out)
        self.preview.set_image(out)
        if refresh_thumb:
            s.thumb = to_pixmap(cv2.resize(out, (THUMB_W, int(THUMB_W * out.shape[0] / out.shape[1])),
                                           interpolation=cv2.INTER_AREA))

    # ---------------------------------------------------------------- экспорт
    def do_export(self):
        items = [dict(path=s.path, quad=s.quad.copy(),
                      auto_quad=None if s.auto_quad is None else s.auto_quad.copy(), status=s.status)
                 for s in (self.slides[it.data(Qt.UserRole)] for it in self.items())
                 if s.include and s.quad is not None]
        if not items:
            QMessageBox.information(self, "Slides", "Нечего экспортировать — добавь фото.")
            return
        if self.scan and self.scan.isRunning():
            QMessageBox.information(self, "Slides", "Подожди, ещё ищу слайды на фото.")
            return
        fmt = self.fmt_cb.currentData()
        flt = {"pdf": "PDF (*.pdf)", "pptx": "PowerPoint (*.pptx)",
               "both": "PDF и PowerPoint (*.pdf *.pptx)"}[fmt]
        ext = ".pptx" if fmt == "pptx" else ".pdf"
        start = str(Path.home() / "Documents" / (self.source_name + ext))
        f, _ = QFileDialog.getSaveFileName(self, "Сохранить презентацию", start, flt)
        if not f:
            return
        opts = dict(format=fmt, aspect=self.aspect_cb.currentData(), width=1600,
                    enhance=self.enhance_cb.isChecked(), base=Path(f).with_suffix(""),
                    dataset=DATASET_DIR if self.ds_action.isChecked() else None)
        self.export = ExportWorker(items, opts)
        self.export.progress.connect(self.on_export_progress)
        self.export.done.connect(self.on_export_done)
        self.export.failed.connect(lambda m: (self.end_export(),
                                              QMessageBox.critical(self, "Ошибка экспорта", m)))
        self.export_btn.setEnabled(False)
        self.prog.setRange(0, len(items) * 2)
        self.prog.setValue(0)
        self.prog.show()
        self.export.start()

    def on_export_progress(self, i, n, text):
        self.prog.setMaximum(n)
        self.prog.setValue(i)
        self.status_lbl.setText(text)

    def end_export(self):
        self.export_btn.setEnabled(True)
        self.prog.hide()
        self.update_status()

    def open_dataset_dir(self):
        DATASET_DIR.mkdir(exist_ok=True)
        os.startfile(DATASET_DIR)

    def on_export_done(self, outs, note):
        self.end_export()
        box = QMessageBox(self)
        box.setWindowTitle("Готово")
        text = "Презентация сохранена:\n\n" + "\n".join(str(o) for o in outs)
        box.setText(text + (f"\n\n{note}" if note else ""))
        open_b = box.addButton("Открыть", QMessageBox.AcceptRole)
        folder_b = box.addButton("Показать в папке", QMessageBox.ActionRole)
        box.addButton("Закрыть", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is open_b:
            os.startfile(outs[0])
        elif box.clickedButton() is folder_b:
            subprocess.Popen(["explorer", "/select,", str(outs[0])])

    # ---------------------------------------------------------------- прочее
    def update_status(self, scanning=False):
        self.clear_btn.setEnabled(bool(self.slides))
        if not self.slides:
            self.status_lbl.setText("Добавь фото слайдов, чтобы начать")
            return
        inc = sum(s.include for s in self.slides)
        miss = sum(s.status == "missing" for s in self.slides)
        dup = sum(s.status == "dupe" for s in self.slides)
        chk = sum(s.status == "check" for s in self.slides)
        parts = [f"Фото: {len(self.slides)}", f"в презентации: {inc}"]
        if chk:
            parts.append(f"<span style='color:{STATUS['check'][0]}'>проверь: {chk}</span>")
        if miss:
            parts.append(f"<span style='color:{STATUS['missing'][0]}'>не найдено: {miss}</span>")
        if dup:
            parts.append(f"дублей: {dup}")
        if scanning:
            parts.append("ищу слайды…")
        self.status_lbl.setText("   ·   ".join(parts))

    def clear_all(self):
        if not self.slides:
            return
        if self.export and self.export.isRunning():
            QMessageBox.information(self, "Slides", "Подожди, идёт экспорт.")
            return
        edited = sum(s.status == "manual" for s in self.slides)
        if edited:
            ans = QMessageBox.question(
                self, "Очистить всё?",
                f"Ручных правок углов: {edited}. Они пропадут.\nОчистить и начать заново?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        if self.scan:
            self.scan.stop = True
            self.scan.wait()
            self.scan = None
        self.slides.clear()
        self.list.blockSignals(True)
        self.list.clear()
        self.list.blockSignals(False)
        self.cur = None
        self.editor.scene().clear()
        self.editor.handles, self.editor.pix, self.editor.disp = [], None, None
        self.editor.loupe.hide()
        self.preview.set_image(None)
        self.info.clear()
        self.cache.d.clear()
        for t in self.tmpdirs:  # распакованные zip больше не нужны
            t.cleanup()
        self.tmpdirs.clear()
        self.source_name = "lecture"
        self.prog.hide()
        self.stack.setCurrentIndex(0)
        self.update_status()

    def closeEvent(self, e):
        if self.scan and self.scan.isRunning():
            self.scan.stop = True
            self.scan.wait()
        if self.export and self.export.isRunning():
            self.export.wait()
        for t in self.tmpdirs:
            t.cleanup()
        super().closeEvent(e)


STYLE = f"""
* {{ font-family: 'Segoe UI'; font-size: 13px; color: #e8e6f0; }}
QMainWindow, QStackedWidget {{ background: #17161c; }}
QToolBar {{ background: #1d1c23; border: none; border-bottom: 1px solid #2b2934; padding: 0; }}
#panel {{ background: #1d1c23; }}
#caption {{ color: #7d7a8a; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
#preview {{ background: #0f0e13; border-radius: 10px; }}
#drop {{ border: 2px dashed #3a3746; border-radius: 18px; margin: 40px; background: #1a1920; }}
QSplitter::handle {{ background: #2b2934; }}
QPushButton, QToolButton, QComboBox {{
    background: #2a2833; border: 1px solid #36333f; border-radius: 8px; padding: 6px 14px; }}
QPushButton:hover, QToolButton:hover, QComboBox:hover {{ background: #34313f; border-color: #4a4658; }}
QPushButton:disabled {{ color: #6f6c7c; }}
QPushButton#ghost {{ background: transparent; border-color: #36333f; color: #c9c6d6; }}
QPushButton#ghost:hover {{ background: #3a2530; border-color: #ff5d73; color: #ffd0d7; }}
QPushButton#ghost:disabled {{ color: #55525f; border-color: #2b2934; }}
QPushButton#primary {{ background: {ACCENT}; border: none; font-weight: 600; padding: 7px 22px; color: white; }}
QPushButton#primary:hover {{ background: #9d83ff; }}
QPushButton#primary:disabled {{ background: #4b4370; color: #b9b2d8; }}
QToolButton::menu-indicator {{ image: none; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: #24222c; border: 1px solid #36333f; selection-background-color: {ACCENT}; }}
QMenu {{ background: #24222c; border: 1px solid #36333f; padding: 4px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {ACCENT}; }}
QCheckBox::indicator, QListWidget::indicator {{ width: 16px; height: 16px; border-radius: 4px;
    border: 1px solid #4a4658; background: #24222c; }}
QCheckBox::indicator:checked, QListWidget::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ border-radius: 8px; padding: 4px; }}
QListWidget::item:hover {{ background: #26242e; }}
QListWidget::item:selected {{ background: #332d4d; border: 1px solid {ACCENT}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #3a3746; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #3a3746; border-radius: 4px; min-width: 30px; }}
QStatusBar {{ background: #1d1c23; border-top: 1px solid #2b2934; color: #9a97a8; }}
QStatusBar QLabel {{ color: #9a97a8; padding: 2px 8px; }}
QProgressBar {{ background: #2a2833; border: none; border-radius: 4px; height: 8px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QMessageBox {{ background: #1d1c23; }}
"""


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        w.add_paths([Path(a) for a in sys.argv[1:]])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
