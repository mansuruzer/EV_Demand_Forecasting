"""VoltQueue - 'Veri' sekmesi: gerçek veriyi içe aktarma ve analiz."""
import os
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox, QCheckBox, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox, QAbstractItemView)

import dataio as di
import simcore as sc


class DataTab(QWidget):
    def __init__(self, main, PlotPanel):
        super().__init__()
        self.main = main
        self.data = {}          # tür → yüklenen veri
        self.fc = None          # son tahmin değerlendirmesi
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Veri tipi:"))
        self.kind = QComboBox()
        for k, n in di.KINDS.items():
            self.kind.addItem(n, k)
        self.kind.currentIndexChanged.connect(self.refresh)
        row.addWidget(self.kind)
        b = QPushButton("Dosya seç (CSV / XLSX)…")
        b.setStyleSheet("font-weight:bold;")
        b.clicked.connect(self.open_file)
        row.addWidget(b)
        b = QPushButton("Şablon oluştur…")
        b.clicked.connect(self.make_template)
        row.addWidget(b)
        self.b_clear = QPushButton("Veriyi kaldır")
        self.b_clear.clicked.connect(self.clear)
        row.addWidget(self.b_clear)
        row.addStretch(1)
        lay.addLayout(row)
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setStyleSheet("background:#f1f8f4; border:1px solid #d5e4dc; border-radius:6px; padding:8px;")
        lay.addWidget(self.help)
        act = QHBoxLayout()
        self.use = QCheckBox("Simülasyonda bu veriyi kullan")
        self.use.toggled.connect(self._use_changed)
        act.addWidget(self.use)
        self.b_prof = QPushButton("Saatlik talep profilini ÖZEL profile aktar")
        self.b_prof.clicked.connect(self.to_custom_profile)
        act.addWidget(self.b_prof)
        self.l_test = QLabel("Test günleri (%):")
        act.addWidget(self.l_test)
        self.test = QSpinBox()
        self.test.setRange(10, 60)
        self.test.setValue(30)
        act.addWidget(self.test)
        self.b_fc = QPushButton("Talep tahminini değerlendir")
        self.b_fc.clicked.connect(self.eval_forecast)
        act.addWidget(self.b_fc)
        self.b_re = QPushButton("Yeniden analiz et (sol paneldeki sınır/trafo ile)")
        self.b_re.clicked.connect(self.refresh)
        act.addWidget(self.b_re)
        act.addStretch(1)
        lay.addLayout(act)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.status)
        sp = QSplitter(Qt.Horizontal)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        sp.addWidget(self.table)
        self.plot = PlotPanel(figsize=(8, 6))
        sp.addWidget(self.plot)
        sp.setSizes([420, 800])
        lay.addWidget(sp, 1)
        self.refresh()

    # ---------------------------------------------------------------- yardımcılar
    def cur(self):
        return self.kind.currentData()

    def active_params(self):
        """Simülasyona eklenecek gizli parametreler."""
        out = {}
        d = self.data.get("sessions")
        if d and d.get("use"):
            out["_sessions"] = d["sessions"]
        d = self.data.get("pv")
        if d and d.get("use"):
            out["_pv_series"] = d["series"]
        return out

    def summary(self):
        parts = []
        d = self.data.get("sessions")
        if d and d.get("use"):
            parts.append(f"{d['n']} gerçek oturum ({d['days']} gün)")
        d = self.data.get("pv")
        if d and d.get("use"):
            parts.append(f"ölçülmüş PV ({d['days']:.0f} gün)")
        return ", ".join(parts)

    def _use_changed(self, on):
        d = self.data.get(self.cur())
        if d is not None:
            d["use"] = on
        self.main.update_data_label()

    # ---------------------------------------------------------------- dosya işlemleri
    def open_file(self):
        k = self.cur()
        fn, _ = QFileDialog.getOpenFileName(self, f"{di.KINDS[k]} dosyası seç", "",
                                            "Veri dosyaları (*.csv *.txt *.xlsx *.xlsm);;Tüm dosyalar (*)")
        if fn:
            self.load(k, fn)

    def load(self, k, fn):
        try:
            d = di.load_file(k, fn, self.main.pp.params())
        except Exception as e:
            QMessageBox.warning(self, "İçe aktarılamadı", str(e))
            return False
        d["use"] = k in ("sessions", "pv")
        self.data[k] = d
        self.fc = None if k == "sessions" else self.fc
        self.kind.setCurrentIndex(list(di.KINDS).index(k))
        self.refresh()
        self.main.update_data_label()
        return True

    def make_template(self):
        k = self.cur()
        fn, _ = QFileDialog.getSaveFileName(self, "Şablonu kaydet", f"sablon_{k}.csv", "CSV (*.csv)")
        if fn:
            di.write_template(k, fn)
            self.main.statusBar().showMessage(f"Şablon yazıldı: {fn}")

    def clear(self):
        self.data.pop(self.cur(), None)
        if self.cur() == "sessions":
            self.fc = None
        self.refresh()
        self.main.update_data_label()

    def to_custom_profile(self):
        d = self.data.get("sessions")
        if not d:
            return
        nd = max(d["days"], 1)
        cnt = np.zeros(24)
        for s in d["sessions"]:
            cnt[int(s["t"] % 24)] += 1
        self.main.pp.set_value("custom_profile", list(np.round(cnt / nd, 3)))
        self.main.pp.set_value("day_seq", "OZEL")
        self.main.statusBar().showMessage("Saatlik geliş profili ÖZEL profile aktarıldı, gün dizisi OZEL yapıldı.")

    def eval_forecast(self):
        d = self.data.get("sessions")
        if not d:
            return
        self.fc = sc.demand_forecast_eval([s["t"] for s in d["sessions"]], d.get("dates"), self.test.value() / 100)
        if not self.fc["ok"]:
            QMessageBox.information(self, "Talep tahmini", self.fc["msg"])
            self.fc = None
        self.refresh()

    # ---------------------------------------------------------------- görüntüleme
    def refresh(self):
        k = self.cur()
        d = self.data.get(k)
        self.help.setText(di.FORMAT_HELP[k])
        is_s, is_pv, is_l = k == "sessions", k == "pv", k == "load"
        self.use.setVisible(is_s or is_pv)
        self.use.setText("Simülasyonda bu oturumları kullan (sentetik araçların yerine)" if is_s
                         else "Simülasyonda bu PV verisini kullan (sentetik profilin yerine)")
        for w in (self.b_prof, self.l_test, self.test, self.b_fc):
            w.setVisible(is_s)
        self.b_re.setVisible(is_l)
        for w in (self.use, self.b_prof, self.b_fc, self.b_re, self.b_clear):
            w.setEnabled(d is not None)
        self.use.blockSignals(True)
        self.use.setChecked(bool(d and d.get("use")))
        self.use.blockSignals(False)
        self.table.clear()
        self.table.setRowCount(0)
        f = self.plot.fig
        f.clear()
        if d is None:
            self.status.setText("Henüz dosya yüklenmedi. 'Şablon oluştur' ile örnek bir dosya alabilirsin.")
            self.plot.draw()
            return
        # önizleme
        hdr, rows = d["preview_hdr"], d["preview_rows"]
        self.table.setColumnCount(len(hdr))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels([str(h) for h in hdr])
        for r, row in enumerate(rows):
            for c in range(len(hdr)):
                v = row[c] if c < len(row) else ""
                self.table.setItem(r, c, QTableWidgetItem("" if v is None else str(v)))
        self.table.resizeColumnsToContents()
        mp = ", ".join(f"{k2} ← {v}" for k2, v in d["mapping"].items())
        info = f"<b>{os.path.basename(d['path'])}</b>: {d['n']} geçerli satır (dosyada {d['n_raw']}). Eşleşen sütunlar: {mp}."
        if d.get("origin"):
            info += f" Başlangıç: {d['origin']:%d.%m.%Y}."
        if d["warnings"]:
            info += "<br><span style='color:#b06000'>" + "<br>".join(d["warnings"]) + "</span>"
        if is_l:
            a = sc.analyze_load(d["t"], d["P"], self.main.pp.params())
            d["analysis"] = a
            lim = self.main.pp.params()["p_grid_max"]
            info += (f"<br><b>Tepe</b> {a['peak']:.1f} kW · <b>ortalama</b> {a['mean']:.1f} kW · <b>yük faktörü</b> {a['load_factor']:.2f} · "
                     f"<b>enerji</b> {a['energy']:,.0f} kWh · <b>{lim:.0f} kW üstü</b> {a['over_h']:.2f} saat ({a['over_kwh']:.0f} kWh) · "
                     f"%90 üstü {a['h90']:.1f} sa · %80 üstü {a['h80']:.1f} sa · <b>trafo sıcak nokta maks</b> {a['th_max']:.1f} °C · "
                     f"eşdeğer yaşlanma {a['aging_h']:.1f} sa").replace(",", ".")
        if is_s and self.fc:
            mA, mB = self.fc["mA"], self.fc["mB"]
            info += (f"<br><b>Talep tahmini</b> ({self.fc['n_train']} gün eğitim, {self.fc['n_test']} gün test"
                     f"{', hafta içi/sonu ayrı' if self.fc['typed'] else ''}): "
                     f"profil ortalaması nRMSE %{mA['nrmse']:.1f}, MAPE %{mA['mape']:.1f}, günlük toplam hata %{mA['daily_err']:.1f} · "
                     f"naif (önceki gün) nRMSE %{mB['nrmse']:.1f}, MAPE %{mB['mape']:.1f}, günlük %{mB['daily_err']:.1f}. "
                     f"Saatlik sayılar Poisson gürültülü olduğundan saatlik nRMSE yüksek çıkar; günlük toplam hata daha anlamlıdır.")
        self.status.setText(info)
        getattr(self, "_plot_" + k)(d)
        self.plot.draw()

    def _plot_sessions(self, d):
        f = self.plot.fig
        ses = d["sessions"]
        t = np.array([s["t"] for s in ses])
        nd = max(d["days"], 1)
        rows = 3 if self.fc else 2
        gs = f.add_gridspec(rows, 2)
        a1 = f.add_subplot(gs[0, 0])
        dates = d.get("dates")
        if dates:
            we = np.array([dates[min(int(x // 24), len(dates) - 1)].weekday() >= 5 for x in t])
            nwe = sum(1 for x in dates if x.weekday() >= 5)
            nwd = len(dates) - nwe
            h = np.arange(24)
            if nwd:
                a1.bar(h - 0.2, np.bincount((t[~we] % 24).astype(int), minlength=24)[:24] / nwd, 0.4, label="Hafta içi", color="#1a73e8")
            if nwe:
                a1.bar(h + 0.2, np.bincount((t[we] % 24).astype(int), minlength=24)[:24] / nwe, 0.4, label="Hafta sonu", color="#e8710a")
            a1.legend()
        else:
            a1.bar(np.arange(24), np.bincount((t % 24).astype(int), minlength=24)[:24] / nd, color="#1a73e8")
        a1.set_title("Saatlik ortalama geliş (araç/saat)", fontsize=9)
        a1.set_xlabel("Saat")
        a2 = f.add_subplot(gs[0, 1])
        per_day = np.bincount((t // 24).astype(int), minlength=nd)
        cols = ["#e8710a" if dates and dates[i].weekday() >= 5 else "#1a73e8" for i in range(nd)] if dates else "#1a73e8"
        a2.bar(np.arange(1, nd + 1), per_day, color=cols)
        a2.set_title("Günlük araç sayısı", fontsize=9)
        a2.set_xlabel("Gün")
        a3 = f.add_subplot(gs[1, 0])
        soc = [s["soc"] for s in ses if s.get("soc") is not None]
        if soc:
            a3.hist(soc, bins=20, color="#188038")
        a3.set_title(f"Başlangıç SoC ({len(soc)} değer)", fontsize=9)
        a4 = f.add_subplot(gs[1, 1])
        caps = [s["cap"] for s in ses if s.get("cap") is not None]
        if caps:
            a4.hist(caps, bins=20, color="#a142f4")
        a4.set_title(f"Batarya kapasitesi kWh ({len(caps)} değer)", fontsize=9)
        if self.fc:
            a5 = f.add_subplot(gs[2, :])
            act = self.fc["actual"].ravel()
            x = np.arange(len(act)) / 24 + self.fc["n_train"] + 1
            a5.step(x, act, where="post", color="k", lw=1, label="Gerçek")
            a5.step(x, self.fc["predA"].ravel(), where="post", color="#188038", lw=1.4, label="Profil ortalaması")
            a5.step(x, self.fc["predB"].ravel(), where="post", color="#e8710a", lw=1, ls="--", label="Naif (önceki gün)")
            a5.set_title("Test günlerinde saatlik geliş tahmini", fontsize=9)
            a5.set_xlabel("Gün")
            a5.legend(ncol=3)

    def _plot_load(self, d):
        a = d["analysis"]
        f = self.plot.fig
        lim = self.main.pp.params()["p_grid_max"]
        ax1 = f.add_subplot(2, 2, (1, 2))
        ax1.plot(a["t"], a["P"], color="#1a73e8", lw=0.9)
        ax1.axhline(lim, color="r", ls="--", lw=1, label=f"Sınır {lim:.0f} kW")
        ax1.fill_between(a["t"], lim, a["P"], where=a["P"] > lim, color="r", alpha=0.25)
        ax1.set_title("Yük zaman serisi", fontsize=9)
        ax1.set_xlabel("Saat (başlangıçtan itibaren)")
        ax1.set_ylabel("kW")
        ax1.legend(loc="upper right")
        ax2 = f.add_subplot(2, 2, 3)
        x = np.arange(len(a["ldc"])) * a["dt"]
        ax2.plot(x, a["ldc"], color="#1a73e8")
        ax2.axhline(lim, color="r", ls="--", lw=1)
        ax2.set_title("Yük süresi eğrisi", fontsize=9)
        ax2.set_xlabel("Saat")
        ax2.set_ylabel("kW")
        ax3 = f.add_subplot(2, 2, 4)
        im = ax3.imshow(a["heat"], aspect="auto", cmap="magma", origin="upper", extent=[0, 24, a["days"] + 0.5, 0.5])
        ax3.set_title("Gün × saat ortalama yük (kW)", fontsize=9)
        ax3.set_xlabel("Saat")
        ax3.set_ylabel("Gün")
        ax3.grid(False)
        if a["days"] <= 31:
            ax3.set_yticks(range(1, a["days"] + 1))
        f.colorbar(im, ax=ax3)
        ax1b = ax1.twinx()
        ax1b.plot(a["t"], a["theta_h"], color="#c5221f", lw=0.8, alpha=0.7)
        ax1b.set_ylabel("Trafo sıcak nokta (°C)", color="#c5221f", fontsize=8)
        ax1b.grid(False)

    def _plot_pv(self, d):
        f = self.plot.fig
        ax1 = f.add_subplot(2, 1, 1)
        ax1.plot(d["t"], d["v"], color="#e37400", lw=0.9)
        ax1.set_title("PV üretimi (kW)", fontsize=9)
        ax1.set_xlabel("Saat (başlangıçtan itibaren)")
        ax2 = f.add_subplot(2, 1, 2)
        t = np.asarray(d["t"]) % 24
        v = np.asarray(d["v"])
        h = np.arange(24)
        m = [v[(t >= x) & (t < x + 1)].mean() if ((t >= x) & (t < x + 1)).any() else 0 for x in h]
        ax2.bar(h, m, color="#fbbc04")
        e_tot = float(np.sum(d["series"]["values"]) * d["series"]["dt_h"])
        ax2.set_title(f"Ortalama günlük profil · tepe {v.max():.1f} kW · {e_tot:,.0f} kWh".replace(",", "."), fontsize=9)
        ax2.set_xlabel("Saat")
