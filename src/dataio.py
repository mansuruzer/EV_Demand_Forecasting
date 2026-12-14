"""VoltQueue - veri içe aktarma: CSV/TXT/XLSX okuma, sütun eşleme, zaman ayrıştırma, şablonlar."""
import csv, io, math, os, re, datetime as dt
import numpy as np

KINDS = {
    "sessions": "Şarj oturumları",
    "load": "Ölçülmüş yük zaman serisi",
    "pv": "PV / ışınım zaman serisi",
}

# her alan için kabul edilen sütun adları (küçük harf, Türkçe karakterler sadeleştirilmiş)
ALIASES = {
    "sessions": {
        "time": ["gelis", "gelis_zamani", "varis", "arrival", "arrival_time", "connection_time", "connectiontime",
                 "start", "start_time", "baslangic", "zaman", "tarih", "datetime", "timestamp", "saat"],
        "cap": ["kapasite", "kapasite_kwh", "batarya_kwh", "battery_kwh", "capacity", "capacity_kwh", "ekap"],
        "soc": ["soc0", "soc", "baslangic_soc", "soc_start", "initial_soc", "soc_baslangic"],
        "target": ["hedef", "hedef_soc", "soc_hedef", "target", "target_soc", "soc_end", "soc_target"],
        "pveh": ["arac_kw", "arac_gucu", "arac_gucu_kw", "max_power", "max_kw", "vehicle_kw", "pmax", "pnom"],
        "energy": ["enerji", "enerji_kwh", "energy", "kwh", "kwhdelivered", "kwh_delivered", "energy_kwh"],
    },
    "load": {
        "time": ["zaman", "tarih", "datetime", "timestamp", "time", "tarih_saat", "saat"],
        "p": ["guc", "guc_kw", "yuk", "yuk_kw", "p", "p_kw", "power", "power_kw", "load", "load_kw", "kw", "aktif_guc"],
    },
    "pv": {
        "time": ["zaman", "tarih", "datetime", "timestamp", "time", "tarih_saat", "saat"],
        "pv": ["pv", "pv_kw", "uretim", "uretim_kw", "pv_power", "power_kw", "p_kw"],
        "ghi": ["ghi", "g", "isinim", "isinim_wm2", "irradiance", "g_i", "gi", "g(i)", "ghi_wm2"],
    },
}
REQUIRED = {"sessions": ["time"], "load": ["time", "p"], "pv": ["time"]}

FORMAT_HELP = {
    "sessions": (
        "<b>Her satır bir araç (şarj oturumu).</b><br>"
        "<b>gelis</b> (zorunlu): tarih-saat (2026-05-01 08:15 / 01.05.2026 08:15) ya da ilk gün 00:00'dan itibaren saat (8,25).<br>"
        "<b>kapasite_kWh</b>, <b>soc0</b> (0–1 ya da %), <b>hedef_soc</b>, <b>arac_kW</b>, <b>enerji_kWh</b>: isteğe bağlı. "
        "soc0 yoksa enerji_kWh'tan hesaplanır; eksik alanlar sol paneldeki talep parametrelerinden rastgele doldurulur.<br>"
        "Simülasyonda bu araçlar sentetik araçların yerine geçer; gün sayısı veriden alınır."),
    "load": (
        "<b>Her satır bir ölçüm.</b> <b>zaman</b> (tarih-saat ya da saat) ve <b>guc_kW</b> (istasyon/trafo yükü). "
        "Yük eğrisi, tepe ve sınır aşımı, yük süresi eğrisi, günlük ısı haritası ve trafo ısınması çıkarılır. "
        "Sınır ve trafo parametreleri sol panelden alınır."),
    "pv": (
        "<b>Her satır bir ölçüm.</b> <b>zaman</b> ve <b>pv_kW</b> (panel çıkışı) ya da <b>ghi</b> (W/m², PVGIS gibi). "
        "ghi verilirse PV kurulu gücü ve sıcaklık katsayısıyla kW'a çevrilir. Simülasyonda sentetik PV profilinin yerine geçer; "
        "veri simülasyondan kısaysa tekrarlanır."),
}

TEMPLATES = {
    "sessions": ("gelis;kapasite_kWh;soc0;hedef_soc;arac_kW",
                 [("2026-05-01 07:42", 64, 0.22, 0.9, 150), ("2026-05-01 08:05", 77, 0.31, 0.85, 100),
                  ("2026-05-01 08:20", 58, 0.18, 0.9, 50), ("2026-05-01 12:47", 82, 0.40, 0.8, 200),
                  ("2026-05-01 18:55", 70, 0.15, 0.9, 150), ("2026-05-02 09:10", 60, 0.25, 0.9, 100)]),
    "load": ("zaman;guc_kW",
             [("2026-05-01 00:00", 42.5), ("2026-05-01 00:15", 38.0), ("2026-05-01 00:30", 35.2),
              ("2026-05-01 08:00", 280.4), ("2026-05-01 08:15", 352.9), ("2026-05-01 08:30", 401.7)]),
    "pv": ("zaman;pv_kW",
           [("2026-05-01 06:00", 2.1), ("2026-05-01 07:00", 18.5), ("2026-05-01 08:00", 45.3),
            ("2026-05-01 12:00", 128.4), ("2026-05-01 17:00", 40.2), ("2026-05-01 20:00", 0.0)]),
}


def norm(s):
    s = str(s).strip().lower()
    for a, b in zip("çğıöşüâî", "cgiosuai"):
        s = s.replace(a, b)
    s = re.sub(r"\[.*?\]|\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9_]+", "_", s).strip("_")
    return s


def write_template(kind, path):
    hdr, rows = TEMPLATES[kind]
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write(hdr + "\n")
        for r in rows:
            fh.write(";".join(str(x).replace(".", ",") if isinstance(x, float) else str(x) for x in r) + "\n")


def read_table(path):
    """Başlık + satırlar (str) döndürür. CSV/TXT (ayraç otomatik) ve XLSX."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.worksheets[0]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        rows = [r for r in rows if any(c not in (None, "") for c in r)]
        if not rows:
            raise ValueError("Excel sayfası boş.")
        hdr = [str(c) if c is not None else f"sutun{i + 1}" for i, c in enumerate(rows[0])]
        return hdr, rows[1:]
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    lines = [l for l in txt.splitlines() if l.strip()]
    if not lines:
        raise ValueError("Dosya boş.")
    head = lines[0]
    delim = max([";", "\t", ","], key=lambda d: head.count(d))
    if head.count(delim) == 0:
        delim = ";"
    rd = csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)
    rows = list(rd)
    return rows[0], rows[1:]


def to_float(v):
    if v is None:
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip().replace("%", "")
    if not s:
        return np.nan
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


DT_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%d.%m.%Y %H:%M:%S",
              "%d.%m.%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%Y%m%d:%H%M", "%Y/%m/%d %H:%M", "%d-%m-%Y %H:%M",
              "%Y-%m-%d", "%d.%m.%Y"]


def to_time(v):
    """datetime ya da float saat döndürür."""
    if isinstance(v, dt.datetime):
        return v
    if isinstance(v, dt.date):
        return dt.datetime(v.year, v.month, v.day)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    s2 = re.sub(r"([+-]\d\d:?\d\d|Z)$", "", s).split(".")[0] if re.search(r"\d{4}-\d\d-\d\dT", s) else s
    for f in DT_FORMATS:
        try:
            return dt.datetime.strptime(s2, f)
        except ValueError:
            pass
    if re.fullmatch(r"\d{1,2}:\d\d(:\d\d)?", s):
        hh, mm, *ss = s.split(":")
        return int(hh) + int(mm) / 60 + (int(ss[0]) / 3600 if ss else 0)
    f = to_float(s)
    return f if np.isfinite(f) else None


def map_columns(kind, hdr):
    nh = [norm(h) for h in hdr]
    out = {}
    for field, names in ALIASES[kind].items():
        for i, h in enumerate(nh):
            if h in names or any(h.startswith(n + "_") for n in names if len(n) > 2):
                out[field] = i
                break
    return out


def times_to_hours(vals):
    """Zaman listesini ilk günün 00:00'ından itibaren saate çevirir. (saatler, gün_tarihleri|None, köken)"""
    dts = [v for v in vals if isinstance(v, dt.datetime)]
    if dts and len(dts) >= 0.8 * len([v for v in vals if v is not None]):
        origin = dt.datetime.combine(min(dts).date(), dt.time())
        hours = [((v - origin).total_seconds() / 3600 if isinstance(v, dt.datetime) else np.nan) for v in vals]
        nd = int(math.ceil((max(h for h in hours if np.isfinite(h)) + 1e-9) / 24)) if hours else 1
        dates = [(origin + dt.timedelta(days=i)).date() for i in range(max(nd, 1))]
        return np.array(hours, float), dates, origin
    return np.array([v if isinstance(v, float) else np.nan for v in vals], float), None, None




def load_file(kind, path, p):
    """Dosyayı okur, eşler, temizler. dict(kind, rows, warnings, preview_hdr, preview_rows, ...) döndürür."""
    hdr, rows = read_table(path)
    cm = map_columns(kind, hdr)
    miss = [f for f in REQUIRED[kind] if f not in cm]
    if kind == "pv" and "pv" not in cm and "ghi" not in cm:
        miss.append("pv_kW ya da ghi")
    if miss:
        raise ValueError(f"Gerekli sütun bulunamadı: {', '.join(miss)}.\nBulunan başlıklar: {', '.join(map(str, hdr))}")
    warn = []
    tvals = [to_time(r[cm["time"]]) if cm["time"] < len(r) else None for r in rows]
    hours, dates, origin = times_to_hours(tvals)
    good = np.isfinite(hours)
    if (~good).sum():
        warn.append(f"{int((~good).sum())} satırda zaman okunamadı, atlandı.")
    get = lambda r, f: to_float(r[cm[f]]) if f in cm and cm[f] < len(r) else np.nan
    out = dict(kind=kind, path=path, header=hdr, mapping={f: hdr[i] for f, i in cm.items()}, origin=origin, dates=dates,
               preview_hdr=hdr, preview_rows=rows[:300], n_raw=len(rows), warnings=warn)
    if kind == "sessions":
        ses = []
        for r, h, ok in zip(rows, hours, good):
            if not ok:
                continue
            s = dict(t=float(h), cap=get(r, "cap"), soc=get(r, "soc"), target=get(r, "target"),
                     pveh=get(r, "pveh"), energy=get(r, "energy"))
            for f in ("soc", "target"):
                if np.isfinite(s[f]) and s[f] > 1.0:
                    s[f] /= 100.0
            ses.append({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in s.items()})
        if not ses:
            raise ValueError("Geçerli oturum bulunamadı.")
        t0 = min(s["t"] for s in ses)
        if t0 < 0:
            for s in ses:
                s["t"] -= math.floor(t0 / 24) * 24
        for f, lab in (("cap", "kapasite"), ("soc", "soc0"), ("pveh", "araç gücü")):
            n_miss = sum(1 for s in ses if s.get(f) is None)
            if n_miss and not (f == "soc" and all(s.get("energy") is not None for s in ses if s.get("soc") is None)):
                warn.append(f"{n_miss} oturumda {lab} yok → parametrelerden rastgele doldurulacak.")
        out.update(sessions=ses, n=len(ses), days=int(math.ceil(max(s["t"] for s in ses) / 24 + 1e-9)) or 1)
    elif kind == "load":
        P = np.array([get(r, "p") for r in rows])
        m = good & np.isfinite(P)
        if (good & ~np.isfinite(P)).sum():
            warn.append(f"{int((good & ~np.isfinite(P)).sum())} satırda güç okunamadı, atlandı.")
        if m.sum() < 2:
            raise ValueError("En az 2 geçerli ölçüm gerekir.")
        out.update(t=hours[m], P=P[m], n=int(m.sum()))
    else:
        t = hours[good]
        if "pv" in cm:
            v = np.array([get(r, "pv") for r in rows])[good]
        else:
            g = np.array([get(r, "ghi") for r in rows])[good]
            Ta = p["tamb_mean"] + p["tamb_amp"] * np.sin(np.pi * ((t % 24) - 9) / 12)
            Tc = Ta + (p["noct"] - 20) / 800 * g
            v = p["pv_kwp"] * g / 1000 * (1 - p["gamma"] * (Tc - 25))
            warn.append(f"ghi → kW: {p['pv_kwp']:.0f} kWp ve γ = {p['gamma']} ile çevrildi.")
        m = np.isfinite(v)
        t, v = t[m], np.clip(v[m], 0, None)
        o = np.argsort(t)
        t, v = t[o], v[o]
        if len(t) < 2:
            raise ValueError("En az 2 geçerli PV ölçümü gerekir.")
        dts = np.diff(t)
        step = float(np.median(dts[dts > 0]))
        grid = np.arange(0, math.ceil((t.max() + step) / 24 - 1e-9) * 24, step)
        vals = np.interp(grid, t, v, left=0, right=0)
        out.update(t=t, v=v, series=dict(dt_h=step, values=vals.tolist()), n=len(t), days=len(grid) * step / 24)
    return out
