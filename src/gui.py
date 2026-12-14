"""EV Şarj İstasyonu Simülatörü - grafik arayüz (PySide6 + matplotlib)."""
import sys, os, json, csv, math, traceback, warnings
import numpy as np
warnings.filterwarnings("ignore", message=".*constrained_layout.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavToolbar
from matplotlib.patches import Patch

from PySide6.QtCore import Qt, QThread, Signal, QSettings, QUrl
from PySide6.QtGui import QAction, QFont, QColor, QBrush, QKeySequence, QIcon, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QSplitter, QTabWidget, QToolBox,
    QScrollArea, QLabel, QPushButton, QDoubleSpinBox, QSpinBox, QCheckBox, QComboBox, QLineEdit, QTableWidget,
    QTableWidgetItem, QHeaderView, QFileDialog, QMessageBox, QProgressBar, QTextBrowser, QGroupBox, QGridLayout,
    QAbstractItemView, QSizePolicy, QStyleFactory)

import simcore as sc
import dataio as di

APP_NAME = "VoltQueue"
APP_VERSION = "1.1.0"
APP_TITLE = f"{APP_NAME} {APP_VERSION} — EV şarj istasyonu simülasyon ve analiz"
ONLINE_VIEWER = "https://claude.ai/artifact/2SUYULHEhb688iASXaDdNo"


def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)
matplotlib.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                            "axes.spines.right": False, "figure.autolayout": False, "legend.fontsize": 8})


# ----------------------------------------------------------------------------------------------
# Yardımcılar
# ----------------------------------------------------------------------------------------------
class Worker(QThread):
    progress = Signal(float)
    ok = Signal(object)
    fail = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.cancelled = False

    def run(self):
        try:
            res = self.fn(lambda f: self.progress.emit(float(f)), lambda: self.cancelled)
            self.ok.emit(res)
        except Exception:
            self.fail.emit(traceback.format_exc())


class PlotPanel(QWidget):
    def __init__(self, parent=None, figsize=(9, 6)):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=100, layout="constrained")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(NavToolbar(self.canvas, self))
        lay.addWidget(self.canvas)

    def draw(self):
        self.canvas.draw_idle()


def fmt_num(v, dec=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{v}"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}".replace(",", ".")
    if a >= 100:
        return f"{v:.1f}".replace(".", ",")
    return f"{v:.{dec}f}".replace(".", ",")


def hhmm(t):
    if t is None or not np.isfinite(t):
        return "–"
    d = int(t // 24)
    h = t - 24 * d
    s = f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}"
    return f"G{d + 1} {s}" if d > 0 else s


def num_item(v, dec=2, text=None):
    it = QTableWidgetItem()
    if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
        it.setData(Qt.EditRole, float(v))
        it.setText(text if text is not None else fmt_num(float(v), dec))
    else:
        it.setText(text if text is not None else ("–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else str(v)))
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


def hour_axis(ax, T):
    span = T[-1] - T[0] if len(T) else 24
    step = 2 if span <= 26 else (6 if span <= 80 else 24)
    ax.set_xlim(T[0], T[-1] + (T[1] - T[0] if len(T) > 1 else 0))
    ax.set_xticks(np.arange(0, T[-1] + step, step))
    ax.set_xlabel("Zaman (saat)")


# ----------------------------------------------------------------------------------------------
# Parametre paneli
# ----------------------------------------------------------------------------------------------
class ParamPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.widgets = {}
        self.labels = {}
        self.defaults = sc.defaults()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self.toolbox = QToolBox()
        groups = []
        for g, *_ in sc.SCHEMA:
            if g not in groups:
                groups.append(g)
        for g in groups:
            w = QWidget()
            form = QFormLayout(w)
            form.setLabelAlignment(Qt.AlignLeft)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            for (gg, key, label, kind, default, ex) in sc.SCHEMA:
                if gg != g:
                    continue
                wid = self._make(key, kind, default, ex)
                lab = QLabel(label)
                lab.setWordWrap(True)
                tip = ex.get("tip", "")
                lab.setToolTip((tip + "\n" if tip else "") + f"anahtar: {key}")
                wid.setToolTip(lab.toolTip())
                self.widgets[key] = (wid, kind)
                self.labels[key] = lab
                form.addRow(lab, wid)
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setWidget(w)
            self.toolbox.addItem(sa, g)
        lay.addWidget(self.toolbox)
        self.widgets["season"][0].currentTextChanged.connect(self._season)
        for key in self.widgets:
            self._mark(key)

    def _make(self, key, kind, default, ex):
        if kind == "float":
            w = QDoubleSpinBox()
            w.setDecimals(ex.get("dec", 1))
            w.setRange(ex.get("min", -1e9), ex.get("max", 1e9))
            w.setSingleStep(ex.get("step", 1.0))
            w.setValue(default)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda *_: self._mark(key))
        elif kind == "int":
            w = QSpinBox()
            w.setRange(ex.get("min", -10 ** 9), ex.get("max", 10 ** 9))
            w.setValue(default)
            w.valueChanged.connect(lambda *_: self._mark(key))
        elif kind == "bool":
            w = QCheckBox()
            w.setChecked(default)
            w.toggled.connect(lambda *_: self._mark(key))
        elif kind == "choice":
            w = QComboBox()
            w.addItems(ex["options"])
            w.setCurrentText(default)
            w.currentTextChanged.connect(lambda *_: self._mark(key))
        elif kind == "str":
            w = QLineEdit(str(default))
            w.textChanged.connect(lambda *_: self._mark(key))
        elif kind == "table24":
            w = QTableWidget(24, 1)
            w.setHorizontalHeaderLabels(["λ (araç/saat)"])
            w.setVerticalHeaderLabels([f"{h:02d}:00" for h in range(24)])
            w.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            w.setMinimumHeight(260)
            for h, v in enumerate(default):
                w.setItem(h, 0, QTableWidgetItem(f"{v:g}"))
            w.itemChanged.connect(lambda *_: self._mark(key))
        else:
            raise ValueError(kind)
        return w

    def _season(self, name):
        if name in sc.SEASONS:
            for k, v in sc.SEASONS[name].items():
                self.widgets[k][0].setValue(v)

    def value(self, key):
        w, kind = self.widgets[key]
        if kind in ("float", "int"):
            return w.value()
        if kind == "bool":
            return w.isChecked()
        if kind == "choice":
            return w.currentText()
        if kind == "str":
            return w.text()
        vals = []
        for h in range(24):
            it = w.item(h, 0)
            try:
                vals.append(max(0.0, float(str(it.text()).replace(",", "."))))
            except Exception:
                vals.append(0.0)
        return vals

    def set_value(self, key, v):
        if key not in self.widgets:
            return
        w, kind = self.widgets[key]
        if kind in ("float", "int"):
            w.setValue(v)
        elif kind == "bool":
            w.setChecked(bool(v))
        elif kind == "choice":
            w.setCurrentText(str(v))
        elif kind == "str":
            w.setText(str(v))
        else:
            for h, x in enumerate(list(v)[:24]):
                w.setItem(h, 0, QTableWidgetItem(f"{float(x):g}"))
        self._mark(key)

    def _mark(self, key):
        try:
            changed = self.value(key) != self.defaults[key]
        except Exception:
            changed = False
        f = self.labels[key].font()
        f.setBold(changed)
        self.labels[key].setFont(f)
        self.labels[key].setStyleSheet("color:#c5221f;" if changed else "")

    def params(self):
        return {k: self.value(k) for k in self.widgets}

    def set_params(self, d):
        for k, v in d.items():
            self.set_value(k, v)

    def reset(self):
        self.set_params(sc.defaults())


# ----------------------------------------------------------------------------------------------
# Ana pencere
# ----------------------------------------------------------------------------------------------
class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1500, 920)
        self.worker = None
        self.scn = None
        self.res = None
        self.mc = None
        self.sweep = None
        self.last_p = None

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(4, 4, 4, 4)
        title = QLabel("<b>Parametreler</b> <span style='color:#666'>(değişen alanlar kırmızı)</span>")
        ll.addWidget(title)
        self.data_lbl = QLabel("")
        self.data_lbl.setWordWrap(True)
        self.data_lbl.setStyleSheet("background:#e6f4ea; color:#0d652d; border-radius:4px; padding:4px 6px;")
        self.data_lbl.hide()
        ll.addWidget(self.data_lbl)
        self.pp = ParamPanel()
        ll.addWidget(self.pp, 1)
        g = QGridLayout()
        self.btn_run = QPushButton("▶  Simülasyonu çalıştır")
        self.btn_run.setStyleSheet("font-weight:bold; padding:6px; background:#1a73e8; color:white;")
        self.btn_run.clicked.connect(self.run_single)
        self.btn_mc = QPushButton("Monte Carlo")
        self.btn_mc.clicked.connect(self.run_mc)
        self.btn_stop = QPushButton("Durdur")
        self.btn_stop.clicked.connect(self.stop)
        self.btn_stop.setEnabled(False)
        b_def = QPushButton("Varsayılanlar")
        b_def.clicked.connect(self.pp.reset)
        b_save = QPushButton("Kaydet…")
        b_save.clicked.connect(self.save_params)
        b_load = QPushButton("Yükle…")
        b_load.clicked.connect(self.load_params)
        g.addWidget(self.btn_run, 0, 0, 1, 3)
        g.addWidget(self.btn_mc, 1, 0)
        g.addWidget(self.btn_stop, 1, 1)
        b_exp = QPushButton("Dışa aktar…")
        b_exp.clicked.connect(self.export)
        g.addWidget(b_exp, 1, 2)
        g.addWidget(b_def, 2, 0)
        g.addWidget(b_save, 2, 1)
        g.addWidget(b_load, 2, 2)
        b_imp = QPushButton("Veri içe aktar…")
        b_imp.clicked.connect(lambda: self.tabs.setCurrentWidget(self.datatab))
        b_web = QPushButton("Web'de göster")
        b_web.clicked.connect(self.show_web)
        g.addWidget(b_imp, 3, 0, 1, 2)
        g.addWidget(b_web, 3, 2)
        ll.addLayout(g)
        left.setMinimumWidth(380)
        split.addWidget(left)

        self.tabs = QTabWidget()
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        split.setSizes([420, 1080])
        self.setCentralWidget(split)

        self._build_summary()
        self._build_timeseries()
        self._build_gantt()
        self._build_vehicles()
        self._build_mc()
        self._build_sweep()
        self._build_dcbus()
        self._build_arch()
        from datatab import DataTab
        self.datatab = DataTab(self, PlotPanel)
        self.tabs.addTab(self.datatab, "Veri içe aktar")
        self._build_notes()

        self.prog = QProgressBar()
        self.prog.setMaximumWidth(300)
        self.prog.setRange(0, 1000)
        self.statusBar().addPermanentWidget(self.prog)
        self.statusBar().showMessage("Hazır. Parametreleri ayarlayıp 'Simülasyonu çalıştır'a basın.")
        if not sc.HAVE_OSQP:
            QMessageBox.warning(self, "OSQP yüklenemedi", "QP çözücüsü yüklenemedi; MPC stratejileri DLM'ye düşecek.\n\n" + sc.OSQP_ERROR)

        m = self.menuBar().addMenu("Dosya")
        for name, fn, key in [("Simülasyonu çalıştır", self.run_single, "F5"), ("Monte Carlo", self.run_mc, "F6"),
                              (None, None, None),
                              ("Parametreleri kaydet…", self.save_params, "Ctrl+S"), ("Parametreleri yükle…", self.load_params, "Ctrl+O"),
                              ("Veri içe aktar…", lambda: self.tabs.setCurrentWidget(self.datatab), "Ctrl+I"),
                              ("Sonuçları dışa aktar (CSV)…", self.export, "Ctrl+E"), ("Sonucu web görüntüleyicide göster", self.show_web, "Ctrl+W"),
                              (None, None, None), ("Çıkış", self.close, "Ctrl+Q")]:
            if name is None:
                m.addSeparator()
                continue
            a = QAction(name, self)
            a.triggered.connect(fn)
            if key:
                a.setShortcut(QKeySequence(key))
            m.addAction(a)
        h = self.menuBar().addMenu("Yardım")
        a = QAction("Model notları", self)
        a.triggered.connect(lambda: self.tabs.setCurrentWidget(self.notes))
        h.addAction(a)
        a = QAction("Çevrim içi web görüntüleyici", self)
        a.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(ONLINE_VIEWER)))
        h.addAction(a)
        a = QAction(f"{APP_NAME} hakkında", self)
        a.triggered.connect(self.about)
        h.addAction(a)
        self.settings = QSettings(APP_NAME, APP_NAME)
        try:
            saved = self.settings.value("params", "")
            if saved:
                self.pp.set_params(json.loads(saved))
                self.statusBar().showMessage("Son oturumdaki parametreler yüklendi ('Varsayılanlar' ile sıfırlanır).")
        except Exception:
            pass

    # ------------------------------------------------------------------ sekmeler
    def _build_summary(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.sum_info = QLabel("Henüz sonuç yok.")
        self.sum_info.setWordWrap(True)
        lay.addWidget(self.sum_info)
        sp = QSplitter(Qt.Horizontal)
        self.sum_table = QTableWidget()
        self.sum_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.sum_table.setAlternatingRowColors(True)
        sp.addWidget(self.sum_table)
        self.sum_plot = PlotPanel(figsize=(6, 6))
        sp.addWidget(self.sum_plot)
        sp.setSizes([620, 520])
        lay.addWidget(sp, 1)
        self.tabs.addTab(w, "Özet")

    def _build_timeseries(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Ayrıntı stratejisi:"))
        self.ts_strat = QComboBox()
        self.ts_strat.currentIndexChanged.connect(self.plot_timeseries)
        row.addWidget(self.ts_strat)
        self.ts_checks = {}
        for key, lab, on in [("grid", "Şebeke gücü", True), ("bal", "Güç dengesi", True), ("queue", "Kuyruk/soket", True),
                             ("trafo", "Trafo sıcaklığı", True), ("eq", "Êq / BESS / ω1", False), ("lam", "Talep λ", False)]:
            c = QCheckBox(lab)
            c.setChecked(on)
            c.toggled.connect(self.plot_timeseries)
            self.ts_checks[key] = c
            row.addWidget(c)
        row.addStretch(1)
        lay.addLayout(row)
        self.ts_plot = PlotPanel(figsize=(10, 8))
        lay.addWidget(self.ts_plot, 1)
        self.tabs.addTab(w, "Zaman serileri")

    def _build_gantt(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Strateji:"))
        self.g_strat = QComboBox()
        self.g_strat.currentIndexChanged.connect(self.plot_gantt)
        row.addWidget(self.g_strat)
        row.addStretch(1)
        lay.addLayout(row)
        self.g_plot = PlotPanel(figsize=(10, 7))
        lay.addWidget(self.g_plot, 1)
        self.tabs.addTab(w, "Soketler")

    def _build_vehicles(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        row.addWidget(QLabel("Strateji:"))
        self.v_strat = QComboBox()
        self.v_strat.currentIndexChanged.connect(self.fill_vehicles)
        row.addWidget(self.v_strat)
        self.v_info = QLabel("")
        row.addWidget(self.v_info)
        row.addStretch(1)
        lay.addLayout(row)
        sp = QSplitter(Qt.Vertical)
        self.v_table = QTableWidget()
        self.v_table.setSortingEnabled(True)
        self.v_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.v_table.setAlternatingRowColors(True)
        sp.addWidget(self.v_table)
        self.v_plot = PlotPanel(figsize=(10, 3.5))
        sp.addWidget(self.v_plot)
        sp.setSizes([450, 330])
        lay.addWidget(sp, 1)
        self.tabs.addTab(w, "Araçlar")

    def _build_mc(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        b = QPushButton("Monte Carlo çalıştır")
        b.clicked.connect(self.run_mc)
        row.addWidget(b)
        row.addWidget(QLabel("Kutu grafiği ölçütü:"))
        self.mc_kpi = QComboBox()
        for k, l, u in sc.KPI_DEFS:
            self.mc_kpi.addItem(f"{l} [{u}]", k)
        self.mc_kpi.setCurrentIndex([k for k, _, _ in sc.KPI_DEFS].index("wait_mean"))
        self.mc_kpi.currentIndexChanged.connect(self.plot_mc)
        row.addWidget(self.mc_kpi)
        row.addWidget(QLabel("Wilcoxon referansı:"))
        self.mc_ref = QComboBox()
        self.mc_ref.currentIndexChanged.connect(self.fill_mc_table)
        row.addWidget(self.mc_ref)
        row.addStretch(1)
        lay.addLayout(row)
        self.mc_info = QLabel("Her gün örneğinde tüm stratejiler aynı PV ve araç gelişlerini görür (eşleştirilmiş karşılaştırma). "
                              "Örnek sayısı: Simülasyon → 'Monte Carlo gün örneği sayısı'.")
        self.mc_info.setWordWrap(True)
        lay.addWidget(self.mc_info)
        sp = QSplitter(Qt.Horizontal)
        self.mc_table = QTableWidget()
        self.mc_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.mc_table.setAlternatingRowColors(True)
        sp.addWidget(self.mc_table)
        self.mc_plot = PlotPanel(figsize=(6, 5))
        sp.addWidget(self.mc_plot)
        sp.setSizes([700, 500])
        lay.addWidget(sp, 1)
        self.tabs.addTab(w, "Monte Carlo")

    def _build_sweep(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("Tarama ayarları")
        gl = QGridLayout(box)
        self.sw_preset = QComboBox()
        self.sw_preset.addItems(["Özel", "Bağlantı kapasitesi: κ → bekleme (S3)", "Pareto: ω2 → PSR / ek süre (MPC-0, S1)",
                                 "ω4 duyarlılığı (S3)", "Ufuk Np duyarlılığı", "PV tahmin hatası (nRMSE)",
                                 "Şebeke sınırı → bekleme", "PV kurulu gücü → SCR", "BESS kapasitesi → tepe güç (kontrolsüz)"])
        self.sw_preset.currentTextChanged.connect(self.apply_preset)
        self.sw_param = QComboBox()
        for (g, k, l, kind, d, ex) in sc.SCHEMA:
            if kind in ("float", "int") and g != "DC Bara Testi" and k not in ("seed", "mc_runs"):
                self.sw_param.addItem(f"{l}  ({g})", k)
        self.sw_start = QDoubleSpinBox(); self.sw_start.setRange(-1e6, 1e6); self.sw_start.setDecimals(4)
        self.sw_stop = QDoubleSpinBox(); self.sw_stop.setRange(-1e6, 1e6); self.sw_stop.setDecimals(4)
        self.sw_n = QSpinBox(); self.sw_n.setRange(2, 100); self.sw_n.setValue(6)
        self.sw_log = QCheckBox("Logaritmik aralık")
        self.sw_runs = QSpinBox(); self.sw_runs.setRange(1, 200); self.sw_runs.setValue(5)
        self.sw_x = QComboBox(); self.sw_x.addItem("Taranan parametre", "__param__")
        self.sw_y = QComboBox()
        for k, l, u in sc.KPI_DEFS:
            self.sw_x.addItem(f"{l} [{u}]", k)
            self.sw_y.addItem(f"{l} [{u}]", k)
        self.sw_y.setCurrentIndex([k for k, _, _ in sc.KPI_DEFS].index("wait_mean"))
        self.sw_x.currentIndexChanged.connect(self.plot_sweep)
        self.sw_y.currentIndexChanged.connect(self.plot_sweep)
        self.sw_thr_on = QCheckBox("Eşik:")
        self.sw_thr_dir = QComboBox(); self.sw_thr_dir.addItems(["≤", "≥"])
        self.sw_thr = QDoubleSpinBox(); self.sw_thr.setRange(-1e9, 1e9); self.sw_thr.setDecimals(2); self.sw_thr.setValue(10)
        for wdg in (self.sw_thr_on, self.sw_thr_dir, self.sw_thr):
            (wdg.toggled if isinstance(wdg, QCheckBox) else (wdg.currentIndexChanged if isinstance(wdg, QComboBox) else wdg.valueChanged)).connect(self.plot_sweep)
        self.sw_param.currentIndexChanged.connect(self._sweep_param_changed)
        b = QPushButton("▶ Taramayı çalıştır")
        b.setStyleSheet("font-weight:bold;")
        b.clicked.connect(self.run_sweep)
        gl.addWidget(QLabel("Hazır analiz:"), 0, 0); gl.addWidget(self.sw_preset, 0, 1, 1, 3)
        gl.addWidget(QLabel("Parametre:"), 1, 0); gl.addWidget(self.sw_param, 1, 1, 1, 3)
        gl.addWidget(QLabel("Başlangıç"), 2, 0); gl.addWidget(self.sw_start, 2, 1)
        gl.addWidget(QLabel("Bitiş"), 2, 2); gl.addWidget(self.sw_stop, 2, 3)
        gl.addWidget(QLabel("Nokta sayısı"), 3, 0); gl.addWidget(self.sw_n, 3, 1)
        gl.addWidget(self.sw_log, 3, 2)
        gl.addWidget(QLabel("Nokta başına gün örneği"), 4, 0); gl.addWidget(self.sw_runs, 4, 1)
        gl.addWidget(QLabel("X ekseni:"), 5, 0); gl.addWidget(self.sw_x, 5, 1, 1, 3)
        gl.addWidget(QLabel("Y ekseni:"), 6, 0); gl.addWidget(self.sw_y, 6, 1, 1, 3)
        th = QHBoxLayout(); th.addWidget(self.sw_thr_on); th.addWidget(self.sw_thr_dir); th.addWidget(self.sw_thr); th.addStretch(1)
        gl.addLayout(th, 7, 0, 1, 3)
        gl.addWidget(b, 7, 3)
        self.sw_note = QLabel("")
        self.sw_note.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(box, 0)
        top.addWidget(self.sw_note, 1)
        lay.addLayout(top)
        sp = QSplitter(Qt.Horizontal)
        self.sw_plot = PlotPanel(figsize=(8, 5))
        sp.addWidget(self.sw_plot)
        self.sw_table = QTableWidget()
        self.sw_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        sp.addWidget(self.sw_table)
        sp.setSizes([800, 400])
        lay.addWidget(sp, 1)
        self.tabs.addTab(w, "Tarama / Duyarlılık")
        self._sweep_param_changed()

    def _build_dcbus(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        b = QPushButton("▶ Basamak testini çalıştır")
        b.clicked.connect(self.run_dcbus)
        row.addWidget(b)
        self.dc_info = QLabel("Ayarlar: sol panel → 'DC Bara Testi'. AFE dış gerilim döngüsü (PI) + iç akım döngüsü (1. derece), "
                              "C·V·dV/dt = P_AFE + P_PV − P_yük/η_buck.")
        self.dc_info.setWordWrap(True)
        row.addWidget(self.dc_info, 1)
        lay.addLayout(row)
        self.dc_plot = PlotPanel(figsize=(10, 7))
        lay.addWidget(self.dc_plot, 1)
        self.tabs.addTab(w, "DC bara testi")

    def _build_arch(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        b = QPushButton("Hesapla")
        b.clicked.connect(self.plot_arch)
        row.addWidget(b)
        self.arch_info = QLabel("")
        self.arch_info.setWordWrap(True)
        row.addWidget(self.arch_info, 1)
        lay.addLayout(row)
        self.arch_plot = PlotPanel(figsize=(9, 5))
        lay.addWidget(self.arch_plot, 1)
        self.tabs.addTab(w, "Mimari verim")

    def _build_notes(self):
        self.notes = QTextBrowser()
        self.notes.setOpenExternalLinks(True)
        self.notes.setHtml(NOTES_HTML)
        self.tabs.addTab(self.notes, "Model notları")

    # ------------------------------------------------------------------ çalıştırma
    def _start(self, fn, on_ok, msg):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Meşgul", "Bir hesaplama zaten çalışıyor.")
            return
        self.worker = Worker(fn)
        self.worker.progress.connect(lambda f: self.prog.setValue(int(1000 * min(max(f, 0), 1))))
        self.worker.ok.connect(lambda r: self._done(on_ok, r))
        self.worker.fail.connect(self._failed)
        for b in (self.btn_run, self.btn_mc):
            b.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.prog.setValue(0)
        self.statusBar().showMessage(msg)
        self.worker.start()

    def _done(self, on_ok, r):
        for b in (self.btn_run, self.btn_mc):
            b.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.prog.setValue(1000)
        try:
            on_ok(r)
        except Exception:
            self._failed(traceback.format_exc())

    def _failed(self, tb):
        for b in (self.btn_run, self.btn_mc):
            b.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.statusBar().showMessage("Hata oluştu.")
        QMessageBox.critical(self, "Hata", tb[-3000:])

    def stop(self):
        if self.worker:
            self.worker.cancelled = True
            self.statusBar().showMessage("Durduruluyor (mevcut gün örneği bitince)…")

    def update_data_label(self):
        s = self.datatab.summary()
        self.data_lbl.setText("Gerçek veri etkin: " + s if s else "")
        self.data_lbl.setVisible(bool(s))

    def closeEvent(self, ev):
        try:
            self.settings.setValue("params", json.dumps(self.pp.params(), ensure_ascii=False))
        except Exception:
            pass
        super().closeEvent(ev)

    def about(self):
        QMessageBox.about(self, f"{APP_NAME} hakkında", f"""<h3>{APP_NAME} {APP_VERSION}</h3>
<p>EV şarj istasyonu simülasyon ve analiz aracı: ortak DC bara ya da AC bara mimarisi, PV, sabit batarya,
trafo ısıl modeli; kontrolsüz, DLM ve tahmin beslemeli MPC enerji yönetimi; gerçek şarj oturumu, yük ve PV verisi analizi.</p>
<p>Geliştiren: Mansur Üzer (Yıldız Teknik Üniversitesi, Elektrik Mühendisliği)</p>
<p>Kullanılan açık kaynak bileşenler: Python, NumPy, SciPy, Matplotlib, Qt for Python (PySide6, LGPLv3), OSQP (Apache 2.0).</p>""")

    def _validated(self):
        p = self.pp.params()
        p.update(self.datatab.active_params())
        try:
            socks = sc.parse_floats(p["sockets"])
            assert socks and all(s > 0 for s in socks), "Soket güçleri pozitif sayılar olmalı."
            cl, pr = sc.parse_floats(p["pveh_classes"]), sc.parse_floats(p["pveh_probs"])
            assert len(cl) == len(pr) and len(cl) > 0, "Araç güç sınıfı ve olasılık sayıları eşit olmalı."
            assert p["cap_max"] >= p["cap_min"], "Kapasite maks ≥ min olmalı."
            assert sc.selected_strategies(p), "En az bir strateji seçin (Simülasyon grubu)."
            sc.Scenario.__init__  # noqa
            if not p.get("_sessions"):
                days = [d.strip().upper() for d in p["day_seq"].split(",") if d.strip()]
                assert days and all(d in ("S1", "S2", "S3", "OZEL", "ÖZEL") for d in days), "Gün dizisi yalnızca S1,S2,S3,OZEL içerebilir."
                assert len(days) <= 31, "Gün dizisi en fazla 31 gün."
            else:
                nd = max(e["t"] for e in p["_sessions"]) / 24
                assert nd <= 62, "İçe aktarılan oturumlar en fazla 62 gün kapsayabilir (daha uzun veriyi bölün)."
        except AssertionError as e:
            QMessageBox.warning(self, "Geçersiz parametre", str(e))
            return None
        if (p["run_mpc0"] and p["w2"] <= 0) or (p["run_mpc"] and p["w2"] <= 0 and p["w4"] <= 0):
            QMessageBox.warning(self, "Uyarı", "ω2 (ve MPC için ω4) sıfır: amaç fonksiyonunda araçları şarj etmeye iten terim yok, "
                                "MPC araçlara güç vermeyecek. Simülasyon yine de çalıştırılıyor.")
        return p

    def run_single(self):
        p = self._validated()
        if p is None:
            return
        self.last_p = p
        self._start(lambda prog, cancel: sc.run_all(p, progress=prog), self._single_done, "Simülasyon çalışıyor…")

    def _single_done(self, r):
        self.scn, self.res = r
        strs = list(self.res.keys())
        for cb in (self.ts_strat, self.g_strat, self.v_strat):
            cb.blockSignals(True)
            cb.clear()
            for s in strs:
                cb.addItem(sc.STRAT_NAME[s], s)
            cb.setCurrentIndex(len(strs) - 1)
            cb.blockSignals(False)
        self.fill_summary()
        self.plot_timeseries()
        self.plot_gantt()
        self.fill_vehicles()
        self.plot_arch()
        self.statusBar().showMessage(f"Tamamlandı: {len(self.scn.evs)} araç, {len(self.scn.days)} gün, tohum {self.scn.seed}.")
        if self.tabs.currentIndex() > 3:
            self.tabs.setCurrentIndex(0)
        if self.scn.sessions:
            self.statusBar().showMessage(f"Tamamlandı: içe aktarılan {len(self.scn.evs)} gerçek oturum, {len(self.scn.days)} gün.")

    def run_mc(self):
        p = self._validated()
        if p is None:
            return
        self.last_p = p
        n = p["mc_runs"]
        self._start(lambda prog, cancel: sc.run_mc(p, n, progress=prog, cancel=cancel), self._mc_done,
                    f"Monte Carlo: {n} gün örneği…")

    def _mc_done(self, mc):
        self.mc = mc
        self.mc_ref.blockSignals(True)
        self.mc_ref.clear()
        for s in mc:
            self.mc_ref.addItem(sc.STRAT_NAME[s], s)
        if "dlm" in mc:
            self.mc_ref.setCurrentIndex(list(mc).index("dlm"))
        self.mc_ref.blockSignals(False)
        n = len(next(iter(next(iter(mc.values())).values())))
        self.mc_info.setText(f"{n} gün örneği tamamlandı (tohum {self.last_p['seed']}…{self.last_p['seed'] + n - 1}, "
                             f"gün dizisi {self.last_p['day_seq']}). Tablo: ortalama ± std; p: eşleştirilmiş Wilcoxon işaretli "
                             f"sıralar testi (α = 0,05, kalın = anlamlı).")
        self.fill_mc_table()
        self.plot_mc()
        self.tabs.setCurrentWidget(self.mc_table.parentWidget().parentWidget())
        self.statusBar().showMessage("Monte Carlo tamamlandı.")

    def run_sweep(self):
        p = self._validated()
        if p is None:
            return
        key = self.sw_param.currentData()
        a, b, n = self.sw_start.value(), self.sw_stop.value(), self.sw_n.value()
        if self.sw_log.isChecked() and a > 0 and b > 0:
            vals = np.geomspace(a, b, n)
        else:
            vals = np.linspace(a, b, n)
        if isinstance(p[key], int) and not isinstance(p[key], bool):
            vals = np.unique(np.round(vals).astype(int))
        runs = self.sw_runs.value()
        self.last_p = p
        self.sweep_key = key
        self._start(lambda prog, cancel: sc.run_sweep(p, key, list(vals), runs, progress=prog, cancel=cancel),
                    self._sweep_done, f"Tarama: {key}, {len(vals)} nokta × {runs} gün…")

    def _sweep_done(self, r):
        self.sweep = r
        self.plot_sweep()
        self.statusBar().showMessage("Tarama tamamlandı.")

    def run_dcbus(self):
        p = self.pp.params()
        self._start(lambda prog, cancel: sc.dcbus_test(p), self.plot_dcbus, "DC bara testi…")

    # ------------------------------------------------------------------ özet
    def fill_summary(self):
        res, scn, p = self.res, self.scn, self.scn.p
        strs = list(res.keys())
        t = self.sum_table
        t.clear()
        t.setColumnCount(len(strs))
        t.setRowCount(len(sc.KPI_DEFS))
        t.setHorizontalHeaderLabels([sc.STRAT_SHORT[s] for s in strs])
        t.setVerticalHeaderLabels([f"{l} [{u}]" for k, l, u in sc.KPI_DEFS])
        for r, (k, l, u) in enumerate(sc.KPI_DEFS):
            vals = [res[s]["kpi"][k] for s in strs]
            for c, v in enumerate(vals):
                it = num_item(v)
                if k in ("over_min", "over_kwh") and np.isfinite(v) and v > 0:
                    it.setForeground(QBrush(QColor("#c5221f")))
                t.setItem(r, c, it)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        socks = sc.parse_floats(p["sockets"])
        self.sum_info.setText(
            f"<b>Gün dizisi:</b> {', '.join(scn.days)} &nbsp; <b>Tohum:</b> {scn.seed} &nbsp; <b>Δt:</b> {scn.dt_min} dk &nbsp; "
            f"<b>Araç:</b> {len(scn.evs)} &nbsp; <b>Soket:</b> {len(socks)} ({sum(socks):.0f} kW kurulu, "
            f"oran {sum(socks) / p['p_grid_max']:.2f}) &nbsp; <b>Sınır:</b> {p['p_grid_max']:.0f} kW &nbsp; "
            f"<b>PV:</b> {p['pv_kwp'] if p['pv_enable'] else 0:.0f} kWp ({p['sky']}) &nbsp; "
            f"<b>BESS:</b> {p['bess_kwh']:.0f} kWh &nbsp; <b>Ort. geliş enerjisi:</b> {scn.e_per_arrival:.1f} kWh")
        f = self.sum_plot.fig
        f.clear()
        items = [("peak", "Tepe güç [kW]"), ("wait_mean", "Ort. bekleme [dk]"), ("extra_mean", "Ek şarj süresi [dk]"),
                 ("over_min", "Sınır aşımı [dk]"), ("scr", "PV öz tüketim [%]"), ("unfinished", "Bitmeyen [adet]")]
        names = [sc.STRAT_SHORT[s] for s in strs]
        cols = [sc.STRAT_COLOR[s] for s in strs]
        for i, (k, lab) in enumerate(items):
            ax = f.add_subplot(3, 2, i + 1)
            v = [res[s]["kpi"][k] for s in strs]
            ax.bar(range(len(strs)), np.nan_to_num(v), color=cols)
            if k == "peak":
                ax.axhline(p["p_grid_max"], color="k", ls="--", lw=1)
            ax.set_title(lab, fontsize=9)
            ax.set_xticks(range(len(strs)))
            ax.set_xticklabels(names, rotation=20, fontsize=7)
            for j, x in enumerate(v):
                if np.isfinite(x):
                    ax.text(j, x, fmt_num(x, 1), ha="center", va="bottom", fontsize=7)
        self.sum_plot.draw()

    # ------------------------------------------------------------------ zaman serileri
    def plot_timeseries(self):
        if not self.res:
            return
        scn, res, p = self.scn, self.res, self.scn.p
        sel = self.ts_strat.currentData() or list(res)[-1]
        panels = [k for k, c in self.ts_checks.items() if c.isChecked()]
        f = self.ts_plot.fig
        f.clear()
        if not panels:
            self.ts_plot.draw()
            return
        T = scn.T
        axs = f.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
        for ax, key in zip(axs, panels):
            if key == "grid":
                for s, r in res.items():
                    ax.step(T, r["log"]["pgrid"], where="post", color=sc.STRAT_COLOR[s], lw=1.2, label=sc.STRAT_SHORT[s])
                ax.axhline(p["p_grid_max"], color="k", ls="--", lw=1, label="Pgrid,max")
                if sel in ("mpc",) and np.any(res[sel]["log"]["plim"] < p["p_grid_max"] - 1e-6):
                    ax.step(T, res[sel]["log"]["plim"], where="post", color="r", ls=":", lw=1, label="Isıl sınır (MPC)")
                ax.set_ylabel("Şebeke gücü (kW)")
                ax.legend(loc="upper left", bbox_to_anchor=(1.07, 1.0), fontsize=7)
            elif key == "bal":
                L = res[sel]["log"]
                ax.fill_between(T, 0, scn.pv, step="post", color="#fbbc04", alpha=0.35, label="PV (gerçek)")
                ax.step(T, scn.pv_hat, where="post", color="#e37400", lw=0.8, ls="--", label="PV tahmini")
                ax.step(T, L["pev"], where="post", color=sc.STRAT_COLOR[sel], lw=1.4, label="Araçlara verilen")
                ax.step(T, L["ub_sum"], where="post", color="#5f6368", lw=0.8, ls=":", label="Araçların kabul sınırı ΣU")
                ax.step(T, L["pgrid"], where="post", color="#1a73e8", lw=1.0, alpha=0.7, label="Şebeke (− ihracat)")
                if p["bess_kwh"] > 0:
                    ax.step(T, L["bess_p"], where="post", color="#a142f4", lw=1, label="BESS (+deşarj)")
                if L["curtail"].any():
                    ax.step(T, -L["curtail"], where="post", color="#c5221f", lw=1, label="Kırpılan PV (−)")
                ax.axhline(0, color="k", lw=0.5)
                ax.set_ylabel("Güç (kW)")
                ax.set_title(f"Güç dengesi — {sc.STRAT_NAME[sel]}", fontsize=9)
                ax.legend(loc="upper left", bbox_to_anchor=(1.07, 1.0), fontsize=7)
            elif key == "queue":
                for s, r in res.items():
                    ax.step(T, r["log"]["nq"], where="post", color=sc.STRAT_COLOR[s], lw=1.2, label=f"Kuyruk — {sc.STRAT_SHORT[s]}")
                ax2 = ax.twinx()
                ax2.step(T, res[sel]["log"]["nact"], where="post", color="k", lw=0.7, alpha=0.5)
                ax2.set_ylabel(f"Dolu soket ({sc.STRAT_SHORT[sel]})", fontsize=8)
                ax2.set_ylim(0, res[sel]["M"] + 0.5)
                ax2.grid(False)
                ax.set_ylabel("Kuyruktaki araç")
                ax.legend(loc="upper left", bbox_to_anchor=(1.07, 1.0), fontsize=7)
            elif key == "trafo":
                for s, r in res.items():
                    ax.plot(T, r["log"]["theta_h"], color=sc.STRAT_COLOR[s], lw=1.2, label=sc.STRAT_SHORT[s])
                ax.plot(T, scn.Tamb, color="#5f6368", lw=0.8, ls=":", label="Ortam")
                ax.axhline(98, color="r", ls="--", lw=0.8, label="98 °C (bağıl yaşlanma = 1)")
                if p["rule_temp"]:
                    ax.axhline(p["temp_thr"], color="m", ls=":", lw=0.8, label="Isıl kural eşiği")
                ax.set_ylabel("Sıcak nokta (°C)")
                ax.legend(loc="upper left", bbox_to_anchor=(1.07, 1.0), fontsize=7)
            elif key == "eq":
                L = res[sel]["log"]
                ax.step(T, L["eq"], where="post", color="#188038", lw=1.2, label="Êq: karşılanmamış enerji (kWh)")
                ax.set_ylabel("kWh")
                ax2 = ax.twinx()
                ax2.grid(False)
                if p["bess_kwh"] > 0:
                    ax2.plot(T, 100 * L["bess_soc"], color="#a142f4", lw=1, label="BESS SoC (%)")
                    ax2.set_ylabel("BESS SoC (%)")
                if sel in ("mpc", "mpc0"):
                    ax2.step(T, L["w1"] * 100 / max(p["w1"], 1e-9) if p["w1"] > 0 else L["w1"], where="post",
                             color="#c5221f", lw=0.8, ls="--", label="ω1 etkin (% nominal)")
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(1.07, 1.0), fontsize=7)
                ax.set_title(f"{sc.STRAT_NAME[sel]}", fontsize=9)
            elif key == "lam":
                ax.plot(T, scn.lam, color="k", lw=1.2, label="λ(t) gerçek")
                ax.plot(T, scn.lam_hat, color="#1a73e8", lw=0.9, ls="--", label="λ̂(t) tahmin")
                arr = [e["t"] for e in scn.evs]
                ax.plot(arr, np.zeros(len(arr)), "|", color="#c5221f", ms=10, label="Gelişler")
                ax.set_ylabel("araç/saat")
                ax.legend(loc="upper left", bbox_to_anchor=(1.07, 1.0), fontsize=7)
        hour_axis(axs[-1], T)
        self.ts_plot.draw()

    # ------------------------------------------------------------------ gantt
    def plot_gantt(self):
        if not self.res:
            return
        s = self.g_strat.currentData() or list(self.res)[-1]
        r = self.res[s]
        T = self.scn.T
        f = self.g_plot.fig
        f.clear()
        ax, ax2 = f.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
        cmap = matplotlib.colormaps["viridis"]
        pv = sorted(set(e["pveh"] for e in self.scn.evs)) or [1]
        colmap = {v: cmap(i / max(len(pv) - 1, 1)) for i, v in enumerate(pv)}
        for (i, t0, t1, eid, pveh, status) in r["gantt"]:
            ax.barh(i + 1, t1 - t0, left=t0, height=0.7, color=colmap.get(pveh, "gray"),
                    edgecolor="r" if status != "tamamlandı" else "k", lw=0.5)
            if (t1 - t0) > 0.35:
                rgb = colmap.get(pveh, (0.5, 0.5, 0.5, 1))
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                ax.text(t0 + 0.02, i + 1, str(eid), va="center", fontsize=6, color="k" if lum > 0.55 else "w")
        ax.set_yticks(range(1, r["M"] + 1))
        ax.set_yticklabels([f"S{i + 1} ({k:.0f} kW)" for i, k in enumerate(r["sock"])])
        ax.invert_yaxis()
        ax.set_title(f"Soket doluluğu — {sc.STRAT_NAME[s]} (renk: aracın kabul gücü, kırmızı kenar: tamamlanmadı)", fontsize=9)
        ax.legend(handles=[Patch(color=colmap[v], label=f"{v:.0f} kW") for v in pv], loc="upper right", ncol=len(pv), fontsize=7)
        sp = r["log"]["sock_p"].T
        im = ax2.imshow(sp, aspect="auto", origin="upper", cmap="magma",
                        extent=[T[0], T[-1] + self.scn.dt, r["M"] + 0.5, 0.5], interpolation="nearest")
        ax2.set_yticks(range(1, r["M"] + 1))
        ax2.set_ylabel("Soket")
        ax2.set_title("Soket başına şarj gücü (kW)", fontsize=9)
        ax2.grid(False)
        f.colorbar(im, ax=ax2, pad=0.01, label="kW")
        hour_axis(ax2, T)
        self.g_plot.draw()

    # ------------------------------------------------------------------ araçlar
    VCOLS = [("id", "No", 0), ("gun", "Gün", None), ("gelis", "Geliş", "t"), ("baslangic", "Başlangıç", "t"),
             ("bitis", "Ayrılış", "t"), ("soket", "Soket", 0), ("soket_kw", "Soket kW", 0), ("arac_kw", "Araç kW", 0),
             ("kapasite", "Kapasite kWh", 1), ("soc0", "SoC₀", 3), ("soc_son", "SoC son", 3), ("hedef", "Hedef", 3),
             ("enerji", "Enerji kWh", 1), ("bekleme_dk", "Bekleme dk", 1), ("kalma_dk", "Sokette dk", 1),
             ("ideal_dk", "Kısıtsız dk", 1), ("ek_dk", "Ek dk", 1), ("durum", "Durum", None)]

    def fill_vehicles(self):
        if not self.res:
            return
        s = self.v_strat.currentData() or list(self.res)[-1]
        recs = self.res[s]["records"]
        t = self.v_table
        t.setSortingEnabled(False)
        t.clear()
        t.setRowCount(len(recs))
        t.setColumnCount(len(self.VCOLS))
        t.setHorizontalHeaderLabels([c[1] for c in self.VCOLS])
        for r, rec in enumerate(recs):
            for c, (k, lab, dec) in enumerate(self.VCOLS):
                v = rec[k]
                if dec == "t":
                    it = num_item(v, text=hhmm(v))
                elif dec is None:
                    it = num_item(None, text=str(v))
                    if k == "durum" and v != "tamamlandı":
                        it.setForeground(QBrush(QColor("#c5221f")))
                else:
                    it = num_item(v, dec)
                t.setItem(r, c, it)
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()
        ok = sum(1 for x in recs if x["durum"] == "tamamlandı")
        self.v_info.setText(f"{len(recs)} araç, {ok} tamamlandı.")
        f = self.v_plot.fig
        f.clear()
        a1, a2, a3 = f.subplots(1, 3)
        allw = []
        for st, rr in self.res.items():
            w = [x["bekleme_dk"] for x in rr["records"] if np.isfinite(x["baslangic"])]
            allw.append(w)
        mx = max([max(w) for w in allw if w] + [1])
        bins = np.linspace(0, mx, 25)
        for (st, rr), w in zip(self.res.items(), allw):
            a1.hist(w, bins=bins, histtype="step", lw=1.3, color=sc.STRAT_COLOR[st], label=sc.STRAT_SHORT[st])
        a1.set_xlabel("Bekleme (dk)"); a1.set_ylabel("Araç"); a1.legend(); a1.set_title("Bekleme dağılımı", fontsize=9)
        done = [x for x in recs if x["durum"] == "tamamlandı"]
        a2.scatter([x["soc0"] for x in done], [x["kalma_dk"] for x in done], s=12, c=[x["arac_kw"] for x in done], cmap="viridis")
        a2.scatter([x["soc0"] for x in done], [x["ideal_dk"] for x in done], s=6, c="none", edgecolors="r", lw=0.6)
        a2.set_xlabel("Başlangıç SoC"); a2.set_ylabel("Sokette süre (dk)")
        a2.set_title("Süre vs SoC₀ (kırmızı halka: kısıtsız)", fontsize=9)
        a3.hist([x["ek_dk"] for x in done], bins=20, color=sc.STRAT_COLOR[s])
        a3.set_xlabel("Ek şarj süresi (dk)"); a3.set_title(f"Ek süre — {sc.STRAT_SHORT[s]}", fontsize=9)
        self.v_plot.draw()

    # ------------------------------------------------------------------ monte carlo
    def fill_mc_table(self):
        if not self.mc:
            return
        mc = self.mc
        strs = list(mc)
        ref = self.mc_ref.currentData() or strs[0]
        others = [s for s in strs if s != ref]
        cols = [sc.STRAT_SHORT[s] for s in strs] + [f"p: {sc.STRAT_SHORT[ref]} – {sc.STRAT_SHORT[s]}" for s in others]
        t = self.mc_table
        t.clear()
        t.setColumnCount(len(cols))
        t.setRowCount(len(sc.KPI_DEFS))
        t.setHorizontalHeaderLabels(cols)
        t.setVerticalHeaderLabels([f"{l} [{u}]" for k, l, u in sc.KPI_DEFS])
        for r, (k, l, u) in enumerate(sc.KPI_DEFS):
            for c, s in enumerate(strs):
                a = mc[s][k]
                m, sd = np.nanmean(a) if np.isfinite(a).any() else np.nan, np.nanstd(a) if np.isfinite(a).any() else np.nan
                t.setItem(r, c, num_item(m, text=f"{fmt_num(m)} ± {fmt_num(sd)}"))
            for j, s in enumerate(others):
                pv = sc.wilcoxon_p(mc[ref][k], mc[s][k])
                it = num_item(pv, 4, text="–" if not np.isfinite(pv) else f"{pv:.4f}")
                if np.isfinite(pv) and pv < 0.05:
                    fnt = it.font(); fnt.setBold(True); it.setFont(fnt)
                t.setItem(r, len(strs) + j, it)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def plot_mc(self):
        if not self.mc:
            return
        k = self.mc_kpi.currentData()
        strs = list(self.mc)
        f = self.mc_plot.fig
        f.clear()
        ax = f.add_subplot(111)
        data = [self.mc[s][k][np.isfinite(self.mc[s][k])] for s in strs]
        bp = ax.boxplot(data, patch_artist=True, showmeans=True)
        for patch, s in zip(bp["boxes"], strs):
            patch.set_facecolor(sc.STRAT_COLOR[s]); patch.set_alpha(0.5)
        for i, d in enumerate(data):
            ax.plot(np.full(len(d), i + 1) + np.random.default_rng(0).uniform(-0.12, 0.12, len(d)), d, ".", color="k", ms=3, alpha=0.6)
        ax.set_xticks(range(1, len(strs) + 1))
        ax.set_xticklabels([sc.STRAT_SHORT[s] for s in strs], rotation=15)
        ax.set_title(sc.KPI_LABEL[k], fontsize=10)
        if k == "peak" and self.last_p:
            ax.axhline(self.last_p["p_grid_max"], color="k", ls="--", lw=1)
        self.mc_plot.draw()

    # ------------------------------------------------------------------ tarama
    def _sweep_param_changed(self):
        key = self.sw_param.currentData()
        p = self.pp.params()
        v = float(p[key])
        lo = [x for x in sc.SCHEMA if x[1] == key][0][5]
        self.sw_start.setValue(max(lo.get("min", 0), v * 0.5) if v != 0 else lo.get("min", 0))
        self.sw_stop.setValue(min(lo.get("max", 1e6), v * 1.5) if v != 0 else lo.get("max", 1))

    def apply_preset(self, name):
        def setp(key, a, b, n, x="__param__", y="wait_mean", thr=None, logsp=False, runs=5):
            self.sw_param.setCurrentIndex(self.sw_param.findData(key))
            self.sw_start.setValue(a); self.sw_stop.setValue(b); self.sw_n.setValue(n); self.sw_log.setChecked(logsp)
            self.sw_x.setCurrentIndex(self.sw_x.findData(x)); self.sw_y.setCurrentIndex(self.sw_y.findData(y))
            self.sw_runs.setValue(runs)
            if thr is not None:
                self.sw_thr_on.setChecked(True); self.sw_thr_dir.setCurrentIndex(0 if thr[0] == "≤" else 1); self.sw_thr.setValue(thr[1])
            else:
                self.sw_thr_on.setChecked(False)
        pp = self.pp
        note = ""
        if name.startswith("Bağlantı"):
            pp.set_value("day_seq", "S3")
            setp("kappa", 1.0, 3.0, 9, y="wait_mean", thr=("≤", 10))
            note = ("Projenin sanayiye çıktısı: her stratejinin şebeke sınırını koruyarak hizmet verebildiği en yüksek talep çarpanı. "
                    "Gün dizisi S3 yapıldı. Eşik: ort. bekleme ≤ 10 dk (değiştirilebilir).")
        elif name.startswith("Pareto"):
            pp.set_value("day_seq", "S1")
            for k in ("run_unc", "run_dlm", "run_mpc0"):
                pp.set_value(k, True)
            setp("w2", 5, 80, 5, x="psr", y="extra_mean", logsp=True)
            note = ("Ön çalışma Şekil 7'nin karşılığı: ω2 ∈ [5, 80] için PSR ile ek kalma süresi ödünleşimi. "
                    "Hedef bölge (H1): PSR > %15 ve ek süre < 10 dk. Kontrolsüz strateji PSR hesabı için açık olmalı.")
        elif name.startswith("ω4"):
            pp.set_value("day_seq", "S3")
            setp("w4", 0.005, 5, 7, y="wait_mean", logsp=True)
            note = "Kuyruk enerjisi teriminin etkisi: ω4 büyüdükçe MPC kuyruğu eritmeye öncelik verir."
        elif name.startswith("Ufuk"):
            setp("np_h", 3, 24, 6, y="peak")
            note = "Önerideki duyarlılık analizi: Np = 6, 12, 24."
        elif name.startswith("PV tahmin"):
            setp("pv_fc_nrmse", 0, 20, 5, y="over_min")
            note = "%0–%20 nRMSE PV tahmin hatasının sınır aşımı ve tepe güce etkisi (güvenlik katmanı ile)."
        elif name.startswith("Şebeke sınırı"):
            setp("p_grid_max", 250, 600, 8, y="wait_mean", thr=("≤", 10))
            note = "Trafo/bağlantı gücünün hizmet kalitesine etkisi (400–630–1000 kVA karşılaştırmaları için)."
        elif name.startswith("PV kurulu"):
            setp("pv_kwp", 0, 400, 9, y="scr")
            note = "PV büyüdükçe öz tüketim oranı düşer, ihracat/kırpma artar."
        elif name.startswith("BESS"):
            pp.set_value("bess_kw", 150)
            setp("bess_kwh", 0, 600, 7, y="peak")
            note = "Sabit batarya ile tepe tıraşlama: kontrolsüz stratejide tepe güç ve sınır aşımı nasıl azalıyor?"
        if note:
            self.sw_note.setText("<b>Not:</b> " + note)

    def plot_sweep(self):
        if not self.sweep:
            return
        key = self.sweep_key
        xk, yk = self.sw_x.currentData(), self.sw_y.currentData()
        strs = list(self.sweep[0][1].keys())
        f = self.sw_plot.fig
        f.clear()
        ax = f.add_subplot(111)
        plab = [x[2] for x in sc.SCHEMA if x[1] == key][0]
        txt = []
        rows = []
        for s in strs:
            xs, ys, es, xe = [], [], [], []
            for v, mc in self.sweep:
                y = mc[s][yk]
                ys.append(np.nanmean(y) if np.isfinite(y).any() else np.nan)
                es.append(np.nanstd(y) if np.isfinite(y).any() else np.nan)
                if xk == "__param__":
                    xs.append(v); xe.append(0)
                else:
                    x = mc[s][xk]
                    xs.append(np.nanmean(x) if np.isfinite(x).any() else np.nan)
                    xe.append(np.nanstd(x) if np.isfinite(x).any() else 0)
            xs, ys, es = np.array(xs, float), np.array(ys, float), np.array(es, float)
            c = sc.STRAT_COLOR[s]
            ax.errorbar(xs, ys, yerr=es, xerr=None if xk == "__param__" else xe, color=c, marker="o", ms=4, lw=1.4,
                        capsize=2, label=sc.STRAT_NAME[s])
            if xk != "__param__":
                for (v, _), x, y in zip(self.sweep, xs, ys):
                    if np.isfinite(x) and np.isfinite(y):
                        ax.annotate(fmt_num(v), (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points", color=c)
            if self.sw_thr_on.isChecked():
                thr = self.sw_thr.value()
                okm = ys <= thr if self.sw_thr_dir.currentIndex() == 0 else ys >= thr
                pv = np.array([v for v, _ in self.sweep], float)
                okv = pv[okm & np.isfinite(ys)]
                txt.append(f"<b>{sc.STRAT_NAME[s]}</b>: eşiği sağlayan {plab} aralığı → "
                           + (f"{fmt_num(okv.min())} … {fmt_num(okv.max())}" if len(okv) else "yok"))
            for (v, _), x, y, e in zip(self.sweep, xs, ys, es):
                rows.append((sc.STRAT_SHORT[s], v, x, y, e))
        if self.sw_thr_on.isChecked():
            ax.axhline(self.sw_thr.value(), color="r", ls="--", lw=1)
        ax.set_xlabel(plab if xk == "__param__" else sc.KPI_LABEL[xk])
        ax.set_ylabel(sc.KPI_LABEL[yk])
        if self.sw_log.isChecked() and xk == "__param__":
            ax.set_xscale("log")
        ax.legend()
        ax.set_title(f"Tarama: {plab} (nokta başına {len(next(iter(self.sweep[0][1].values()))['peak'])} gün örneği, ort. ± std)", fontsize=9)
        self.sw_plot.draw()
        if txt:
            self.sw_note.setText("<br>".join(txt))
        t = self.sw_table
        t.clear()
        t.setColumnCount(5)
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(["Strateji", "Parametre", "X", "Y ort.", "Y std"])
        for r, row in enumerate(rows):
            t.setItem(r, 0, num_item(None, text=row[0]))
            for c in range(1, 5):
                t.setItem(r, c, num_item(row[c], 3))
        t.resizeColumnsToContents()

    # ------------------------------------------------------------------ DC bara
    def plot_dcbus(self, r):
        p = self.pp.params()
        f = self.dc_plot.fig
        f.clear()
        a1, a2 = f.subplots(2, 1, sharex=True)
        t = r["t"] * 1000
        a1.plot(t, r["V"], color="#1a73e8", lw=1.3, label="Vdc")
        a1.axhline(p["dc_vref"], color="k", lw=0.7, ls=":")
        a1.axhspan(p["dc_vmin"], p["dc_vmax"], color="#34a853", alpha=0.08, label="İzinli bant")
        a1.axhline(p["dc_vmin"], color="#34a853", lw=0.8, ls="--"); a1.axhline(p["dc_vmax"], color="#34a853", lw=0.8, ls="--")
        a1.set_ylabel("Vdc (V)")
        a1.legend(loc="lower right")
        a2.plot(t, r["Pload"], color="#c5221f", lw=1.2, label="Şarj yükü / η_buck")
        a2.plot(t, r["Ppv"], color="#fbbc04", lw=1.2, label="PV")
        a2.plot(t, r["Pafe"], color="#1a73e8", lw=1.2, label="AFE (+ şebekeden)")
        a2.plot(t, r["Pref"], color="#5f6368", lw=0.8, ls=":", label="AFE referansı")
        a2.axhline(p["dc_pafe_max"], color="k", ls="--", lw=0.7)
        a2.set_ylabel("Güç (kW)")
        a2.set_xlabel("Zaman (ms)")
        a2.legend(loc="lower right", ncol=2)
        self.dc_plot.draw()
        state = "bant içinde ✔" if r["inband"] else f"bant dışında {r['out_ms']:.1f} ms ✘"
        if r.get("collapsed"):
            state += " — BARA ÇÖKTÜ (AFE sınırı yetersiz)"
        self.dc_info.setText(f"Vmin = {r['vmin']:.1f} V, Vmax = {r['vmax']:.1f} V → {state}. "
                             f"İpucu: ileri beslemeyi kapatın, Cdc veya Kp'yi değiştirin; AFE sınırını yükün altına çekin.")
        self.statusBar().showMessage("DC bara testi tamamlandı.")

    # ------------------------------------------------------------------ mimari
    def plot_arch(self):
        p = self.pp.params() if not self.scn else self.scn.p
        e_used = None
        s = None
        if self.res:
            s = self.ts_strat.currentData() or list(self.res)[-1]
            e_used = float(self.res[s]["log"]["pv_used"].sum() * self.scn.dt)
        a = sc.architecture(p, e_used)
        f = self.arch_plot.fig
        f.clear()
        ax1, ax2 = f.subplots(1, 2)
        stages_ac = [("MPPT", p["eta_mppt"]), ("Evirici", p["eta_inv"]), ("Doğrultucu", p["eta_rect"]), ("Düşürücü", p["eta_buck"])]
        stages_dc = [("MPPT", p["eta_mppt"]), ("Düşürücü", p["eta_buck"])]
        for ax_y, (name, st) in enumerate([("AC baralı", stages_ac), ("Ortak DC baralı", stages_dc)]):
            cum = 1.0
            for k, (sn, e) in enumerate(st):
                ax1.barh(ax_y, (1 - e) * 100, left=(1 - cum) * 100 if False else sum((1 - x[1]) * 100 for x in st[:k]),
                         color=matplotlib.colormaps["tab10"](k), edgecolor="w")
                ax1.text(sum((1 - x[1]) * 100 for x in st[:k]) + (1 - e) * 50, ax_y, sn, ha="center", va="center", fontsize=7, color="w")
                cum *= e
        ax1.set_yticks([0, 1]); ax1.set_yticklabels(["AC baralı", "Ortak DC baralı"])
        ax1.set_xlabel("Kademe kaybı (%, toplamı ≈ zincir kaybı)")
        ax1.set_title(f"PV→araç verimi: AC {a['eta_ac'] * 100:.1f} %  vs  DC {a['eta_dc'] * 100:.1f} %", fontsize=9)
        if e_used is not None:
            ax2.bar(["AC baralı", "Ortak DC"], [a["e_ev_ac"], a["e_ev_dc"]], color=["#9aa0a6", "#188038"])
            ax2.set_ylabel("PV'den araca ulaşan enerji (kWh)")
            ax2.set_title(f"Bu simülasyon ({sc.STRAT_NAME[s]}): +{a['e_saved']:.1f} kWh", fontsize=9)
            for i, v in enumerate([a["e_ev_ac"], a["e_ev_dc"]]):
                ax2.text(i, v, f"{v:.1f}", ha="center", va="bottom")
            days = len(self.scn.days)
            self.arch_info.setText(
                f"DC mimari PV yolunda %{a['gain_pct']:.2f} daha verimli. Bu simülasyonda araçlara giden PV enerjisi "
                f"{a['e_saved']:.1f} kWh artar (≈ {a['e_saved'] / days * 365:,.0f} kWh/yıl, aynı gün tekrar ederse; "
                f"≈ {a['e_saved'] / days * 365 * p['price_day']:,.0f} TL/yıl gündüz tarifesiyle).")
        else:
            ax2.text(0.5, 0.5, "Enerji karşılaştırması için önce simülasyonu çalıştırın.", ha="center", va="center", transform=ax2.transAxes)
            ax2.axis("off")
            self.arch_info.setText(f"η_AC = {a['eta_ac']:.4f}, η_DC = {a['eta_dc']:.4f} (Denk. 4).")
        self.arch_plot.draw()

    # ------------------------------------------------------------------ dosya
    def save_params(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Parametreleri kaydet", "parametreler.json", "JSON (*.json)")
        if fn:
            with open(fn, "w", encoding="utf-8") as fh:
                json.dump(self.pp.params(), fh, ensure_ascii=False, indent=2)
            self.statusBar().showMessage(f"Kaydedildi: {fn}")

    def load_params(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Parametreleri yükle", "", "JSON (*.json)")
        if fn:
            try:
                with open(fn, encoding="utf-8") as fh:
                    d = json.load(fh)
                self.pp.set_params(d)
                self.statusBar().showMessage(f"Yüklendi: {fn}")
            except Exception as e:
                QMessageBox.warning(self, "Yüklenemedi", str(e))

    def export(self):
        if not self.res and not self.mc and not self.sweep:
            QMessageBox.information(self, "Dışa aktar", "Önce bir simülasyon çalıştırın.")
            return
        d = QFileDialog.getExistingDirectory(self, "Çıktı klasörü seçin")
        if not d:
            return
        n = export_all(d, self.scn.p if self.scn else self.pp.params(), self.scn, self.res, self.mc, self.sweep, getattr(self, "sweep_key", None))
        self.statusBar().showMessage(f"{n} dosya yazıldı: {d}")
        box = QMessageBox(self)
        box.setWindowTitle("Dışa aktar")
        box.setText(f"{n} dosya yazıldı:\n{d}\n\nCSV: ';' ayraçlı, ondalık virgül (Excel TR uyumlu).")
        b_web = box.addButton("Web görüntüleyicide aç", QMessageBox.AcceptRole) if self.res else None
        b_dir = box.addButton("Klasörü aç", QMessageBox.ActionRole)
        box.addButton("Kapat", QMessageBox.RejectRole)
        box.exec()
        if b_web is not None and box.clickedButton() is b_web:
            self.show_web(d)
        elif box.clickedButton() is b_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def show_web(self, folder=None):
        if not self.res:
            QMessageBox.information(self, "Web görüntüleyici", "Önce 'Simülasyonu çalıştır' ile bir sonuç üretin.")
            return
        import tempfile
        d = folder if isinstance(folder, str) and folder else tempfile.mkdtemp(prefix="voltqueue_")
        try:
            path = write_viewer(d, self.scn, self.res)
        except Exception as e:
            QMessageBox.warning(self, "Web görüntüleyici", f"Görüntüleyici oluşturulamadı: {e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        self.statusBar().showMessage(f"Web görüntüleyici açıldı: {path}")


def _csv(path, header, rows):
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.6g}".replace(".", ",")
        return v
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(header)
        for r in rows:
            w.writerow([cell(v) for v in r])


def write_viewer(d, scn, res):
    """Sonuçları gömülü web görüntüleyici (goruntuleyici.html) olarak yazar, yolunu döndürür."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix="vq_exp_")
    export_all(tmp, scn.p, scn, res, None, None, None)
    files = {}
    for fn in os.listdir(tmp):
        if fn.startswith(("zaman_serisi_", "araclar_")) or fn == "parametreler.json":
            with open(os.path.join(tmp, fn), encoding="utf-8-sig") as fh:
                files[fn] = fh.read()
    with open(resource("viewer.html"), encoding="utf-8") as fh:
        html = fh.read()
    payload = json.dumps(files, ensure_ascii=False).replace("</", "<\\/")
    html = html.replace("<script>\n{", f"<script>window.VQ_EMBED = {payload};</script>\n<script>\n{{", 1)
    path = os.path.join(d, "goruntuleyici.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return path


def export_all(d, params, scn, res, mc, sweep, sweep_key):
    n = 0
    params = {k: v for k, v in params.items() if not str(k).startswith("_")}
    with open(os.path.join(d, "parametreler.json"), "w", encoding="utf-8") as fh:
        json.dump(params, fh, ensure_ascii=False, indent=2)
    n += 1
    if res:
        strs = list(res)
        _csv(os.path.join(d, "ozet_olcutler.csv"), ["Ölçüt"] + [sc.STRAT_NAME[s] for s in strs],
             [[sc.KPI_LABEL[k]] + [res[s]["kpi"][k] for s in strs] for k, _, _ in sc.KPI_DEFS]); n += 1
        for s in strs:
            L = res[s]["log"]
            keys = ["pgrid", "pev", "pv", "pv_used", "export", "curtail", "nq", "nact", "plim", "bess_soc", "bess_p",
                    "theta_o", "theta_h", "aging", "K", "w1", "eq", "cost", "ub_sum"]
            M = res[s]["M"]
            hdr = ["saat", "pv_tahmin", "lambda", "lambda_tahmin", "fiyat", "ortam_C"] + keys + [f"soket{i + 1}_kW" for i in range(M)]
            rows = [[scn.T[k], scn.pv_hat[k], scn.lam[k], scn.lam_hat[k], scn.price[k], scn.Tamb[k]] + [L[x][k] for x in keys]
                    + list(L["sock_p"][k]) for k in range(scn.N)]
            _csv(os.path.join(d, f"zaman_serisi_{s}.csv"), hdr, rows); n += 1
            cols = [c[0] for c in Main.VCOLS]
            _csv(os.path.join(d, f"araclar_{s}.csv"), cols, [[r[c] for c in cols] for r in res[s]["records"]]); n += 1
    if mc:
        strs = list(mc)
        runs = len(next(iter(mc[strs[0]].values())))
        rows = []
        for s in strs:
            for i in range(runs):
                rows.append([sc.STRAT_NAME[s], i] + [mc[s][k][i] for k, _, _ in sc.KPI_DEFS])
        _csv(os.path.join(d, "monte_carlo.csv"), ["Strateji", "Örnek"] + [k for k, _, _ in sc.KPI_DEFS], rows); n += 1
    if sweep:
        rows = []
        for v, m in sweep:
            for s in m:
                rows.append([sc.STRAT_NAME[s], v] + [np.nanmean(m[s][k]) if np.isfinite(m[s][k]).any() else np.nan for k, _, _ in sc.KPI_DEFS])
        _csv(os.path.join(d, f"tarama_{sweep_key}.csv"), ["Strateji", sweep_key] + [k for k, _, _ in sc.KPI_DEFS], rows); n += 1
    return n


NOTES_HTML = """
<h2>Model notları</h2>
<p>Bu araç, TÜBİTAK 2209-B önerisindeki 800 V ortak DC baralı, PV destekli hızlı şarj istasyonunun ortalama değer
simülasyonudur. Varsayılanlar önerideki Tablo 2 ve ön çalışma ile aynıdır (6 soket: 4×60 + 2×150 kW, 400 kW şebeke sınırı,
150 kWp PV, Δt = 5 dk, Np = 12).</p>
<h3>Güç dengesi (Denk. 12, düzeltilmiş)</h3>
<p>P<sub>dc</sub> = Σ P<sub>ev,i</sub>/η<sub>buck</sub> − P<sub>pv</sub> − P<sub>BESS</sub>.
P<sub>dc</sub> ≥ 0 ise P<sub>grid</sub> = P<sub>dc</sub>/η<sub>afe</sub>; P<sub>dc</sub> &lt; 0 ise P<sub>grid</sub> = η<sub>afe</sub>·P<sub>dc</sub>
(ihracat) ya da ihracat kapalıysa PV kırpılır.</p>
<h3>Araç modeli (Denk. 10)</h3>
<p>SoC(k+1) = SoC(k) + η<sub>chg</sub>Δt·P/E<sub>kap</sub>. Kabul gücü: SoC &lt; SoC<sub>th</sub> iken P<sub>nom</sub>,
sonra P<sub>nom</sub>·e<sup>−α(SoC−SoC<sub>th</sub>)</sup>. P<sub>nom</sub> = min(soket gücü, aracın kabul gücü). Kabul gücü ayrıca kalan
enerjiyle sınırlanır (hedefi aşmaz). Araç SoC ≥ hedef − tolerans olunca ayrılır.</p>
<h3>Talep</h3>
<p>NHPP (Lewis–Shedler inceltme). S1 hafta içi, S2 hafta sonu, S3 = κ·λ<sub>S1</sub> (Denk. κ), ÖZEL: 24 saatlik tablo.
Gün dizisi ile çok günlü koşu yapılabilir; kuyruk günler arasında taşınır. Talep tahmini λ̂ = λ·(1 + ε), ε yumuşatılmış gürültü (nRMSE).</p>
<h3>Stratejiler</h3>
<ul>
<li><b>Kontrolsüz:</b> her araç kabul gücünde şarj olur, sınır aşılabilir.</li>
<li><b>DLM (eşit kısıntı):</b> sınır aşılacaksa tüm araçlar aynı oranda kısılır (ön çalışmadaki kural tabanlı yöntem).</li>
<li><b>Öncelikli DLM:</b> güç sırayla dağıtılır (en düşük SoC / önce gelen / en yüksek güç), Choudhury vd. tipi öncelik.</li>
<li><b>MPC-0:</b> Denk. 11'in ilk üç terimi (ω4 = 0), kurallar kapalı — ön çalışmadaki MPC.</li>
<li><b>MPC:</b> dört terim + durum tabanlı kurallar (tasarım kararları §4):
ρ̂ = λ̂·W̄/M &lt; eşik ⇒ ω1 = ω1,düşük; kuyruk ≥ N ⇒ ω1 = 0; trafo sıcak nokta ≥ eşik (ve isteğe bağlı kuyruk yok) ⇒ sınır düşürülür.</li>
</ul>
<p>QP: değişkenler P<sub>i,k</sub> ve P<sup>+</sup><sub>grid,k</sub> (yardımcı değişken s<sub>k</sub> ≥ P<sub>grid,k</sub>, s<sub>k</sub> ≥ 0,
s<sub>k</sub> ≤ P<sub>grid,max</sub>). Êq(k+1) = Êq(k) + Ê<sub>gel</sub>(k) − η<sub>chg</sub>Δt ΣP (Denk. 15); Êq(0) = bağlı araçların ve kuyruğun
hedefe kalan enerjisi, Ê<sub>gel</sub> = λ̂Δt·(ortalama geliş enerjisi). Ufukta U<sub>i</sub>(k) tam güç varsayımıyla öngörülür.
Çözücü: OSQP. Çözüm sonrası güvenlik katmanı: ölçülen PV ile sınır aşılacaksa tüm referanslar orantılı küçültülür.</p>
<h3>Trafo ısıl modeli (IEC 60076-7)</h3>
<p>K = |P<sub>grid</sub>| + diğer yük) / S<sub>n</sub>. Δθ<sub>o,∞</sub> = Δθ<sub>or</sub>[(1+RK²)/(1+R)]<sup>x</sup>,
Δθ<sub>h,∞</sub> = H·g<sub>r</sub>·K<sup>y</sup>, birinci derece dinamikler (τ<sub>o</sub>, τ<sub>w</sub>).
Bağıl yaşlanma V = 2<sup>(θ<sub>h</sub>−98)/6</sup>; eşdeğer yaşlanma = ΣV·Δt. Ortam sıcaklığı PV modelindeki T<sub>amb</sub>.</p>
<h3>Sabit batarya (BESS)</h3>
<p>Kural tabanlı: şebeke gücü eşiği aşınca deşarj, PV fazlasında şarj, isteğe bağlı gece şebekeden şarj. DLM/MPC'de
bataryanın anlık deşarj gücü sınıra eklenir. Öneride batarya yoktur; bu modül "trafo büyütme mi, batarya mı" sorusu içindir.</p>
<h3>Ölçütler</h3>
<ul>
<li><b>PSR</b> = (P<sub>tepe,kontrolsüz</sub> − P<sub>tepe</sub>)/P<sub>tepe,kontrolsüz</sub> (aynı gün örneği).</li>
<li><b>SCR</b> = (PV − kırpılan − ihraç edilen)/PV.</li>
<li><b>Ek şarj süresi</b>: aracın soketteki süresi − aynı soketteki kısıtsız (tam güç) süresi; stratejiden bağımsız referans.</li>
<li><b>Little</b>: ölçülen ortalama dolu soket ile λ<sub>etkin</sub>·W<sub>soket</sub> karşılaştırması (tutarlılık denetimi).</li>
<li>Monte Carlo: her örnekte tüm stratejiler aynı PV ve araç dizisini görür; farklar eşleştirilmiş Wilcoxon testiyle sınanır.</li>
</ul>
<h3>Basitleştirmeler</h3>
<ul>
<li>PV: sentetik açık gök profili + Markov bulut modeli (PVGIS verisi değil). Tarife değerleri örnektir.</li>
<li>V<sub>dc</sub> 5 dk'lık enerji yönetimi ölçeğinde modellenmez; ayrı "DC bara testi" sekmesinde ms ölçeğinde incelenir.</li>
<li>Thevenin eşdeğer devresi yerine güç tabanlı CC-CV eğrisi kullanılır.</li>
<li>Soket ataması ve kuyruk disiplini seçilebilir; araç soket değiştirmez.</li>
</ul>
<h3>Kullanım ipuçları</h3>
<ul>
<li>Sol panelde değiştirilen alanlar kırmızı görünür. Parametre setlerini JSON olarak kaydedip yükleyebilirsiniz.</li>
<li>Grafiklerin üstündeki araç çubuğuyla yakınlaştırabilir ve PNG/PDF/SVG olarak kaydedebilirsiniz.</li>
<li>"Tarama / Duyarlılık" sekmesindeki hazır analizler önerinin Bölüm 2.6'daki duyarlılık çalışmalarına karşılık gelir.</li>
</ul>
"""


def selftest():
    """Komut satırı: --selftest  → arayüzsüz kısa doğrulama, sonuç selftest.txt dosyasına yazılır."""
    import tempfile, time
    out = os.path.join(os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__)), "selftest.txt")
    lines = []
    try:
        t = time.time()
        p = sc.defaults()
        for seq in ("S1", "S3"):
            p["day_seq"] = seq
            scn, res = sc.run_all(p)
            for s, r in res.items():
                k = r["kpi"]
                lines.append(f"{seq} {s}: tepe={k['peak']:.1f} kW, bekleme={k['wait_mean']:.1f} dk, tamamlanan={k['served']}/{k['n_arr']}, mpc_fail={k['mpc_fail']}")
        mc = sc.run_mc(p, 3)
        lines.append("MC ok: " + ", ".join(f"{s}={np.mean(v['peak']):.1f}" for s, v in mc.items()))
        d = sc.dcbus_test(p)
        lines.append(f"DC bara: Vmin={d['vmin']:.1f} Vmax={d['vmax']:.1f}")
        app = QApplication.instance() or QApplication(sys.argv)
        w = Main()
        w.last_p = sc.defaults()
        w._single_done(sc.run_all(sc.defaults()))
        w._mc_done(sc.run_mc(sc.defaults(), 2))
        w.plot_dcbus(sc.dcbus_test(w.pp.params()))
        export_all(tempfile.mkdtemp(), w.pp.params(), w.scn, w.res, w.mc, None, None)
        vp = write_viewer(tempfile.mkdtemp(), w.scn, w.res)
        lines.append(f"Görüntüleyici: {os.path.getsize(vp) // 1024} kB")
        # veri içe aktarma
        td = tempfile.mkdtemp()
        for k in di.KINDS:
            fp = os.path.join(td, f"{k}.csv")
            di.write_template(k, fp)
            assert w.datatab.load(k, fp), k
        q = w._validated()
        assert q.get("_sessions") and q.get("_pv_series")
        scn2, res2 = sc.run_all(q, strategies=["dlm", "mpc"])
        lines.append(f"İçe aktarılan oturumlarla: {len(scn2.evs)} araç, {len(scn2.days)} gün, MPC tepe {res2['mpc']['kpi']['peak']:.1f} kW")
        q["arch"] = "AC bara (cihaz başına doğrultucu)"
        scn3, res3 = sc.run_all(q, strategies=["unc"])
        lines.append(f"AC bara: şebeke enerjisi {res3['unc']['kpi']['e_grid']:.1f} kWh")
        assert sc.HAVE_OSQP, "OSQP yok: " + sc.OSQP_ERROR
        lines.append(f"GUI ok, OSQP ok, süre {time.time() - t:.1f} s")
        lines.append("SELFTEST PASSED")
    except Exception:
        lines.append(traceback.format_exc())
        lines.append("SELFTEST FAILED")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle(QStyleFactory.create("Fusion"))
    ico = resource("icon.ico")
    if os.path.exists(ico):
        app.setWindowIcon(QIcon(ico))
    w = Main()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
