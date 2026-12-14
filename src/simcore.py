"""
EV Şarj İstasyonu Simülatörü - çekirdek model
800 V ortak DC baralı, PV destekli hızlı şarj istasyonu (TÜBİTAK 2209-B projesi).

Bileşenler
- PV: NOCT hücre sıcaklığı + sıcaklık katsayılı güç modeli, gök durumu, tahmin hatası (nRMSE)
- Talep: NHPP (thinning), S1/S2/S3(=kappa*S1)/ÖZEL profiller, çok günlü dizi, talep tahmini hatası
- Araç: CC-CV güç kabul eğrisi (Denk. 10), hedef SoC, vazgeçme / kuyruktan ayrılma, azami kalma süresi
- Stratejiler: Kontrolsüz, DLM (eşit kısıntı), Öncelikli DLM, MPC-0 (ön çalışma, w4=0), MPC (w1..w4 + kurallar)
- Sabit batarya (BESS, isteğe bağlı), trafo ısıl modeli (IEC 60076-7), tarife ve maliyet
"""
import math, time
import numpy as np

OSQP_ERROR = ""
try:
    import osqp
    import osqp.ext_builtin  # noqa: F401  (PyInstaller için açık içe aktarma)
    import scipy.sparse as sp
    HAVE_OSQP = True
except Exception as _e:  # pragma: no cover
    HAVE_OSQP = False
    OSQP_ERROR = repr(_e)

STRATEGIES = [
    ("unc",  "Kontrolsüz"),
    ("dlm",  "DLM (eşit kısıntı)"),
    ("dlmp", "Öncelikli DLM"),
    ("mpc0", "MPC-0 (ön çalışma, ω4=0)"),
    ("mpc",  "MPC (ω1–ω4 + kurallar)"),
]
STRAT_NAME = dict(STRATEGIES)
STRAT_SHORT = {"unc": "Kontrolsüz", "dlm": "DLM", "dlmp": "Öncelikli DLM", "mpc0": "MPC-0", "mpc": "MPC"}
STRAT_COLOR = {"unc": "#9aa0a6", "dlm": "#e8710a", "dlmp": "#a142f4", "mpc0": "#1a73e8", "mpc": "#188038"}

# ----------------------------------------------------------------------------------------------
# Parametre şeması: (grup, anahtar, etiket, tür, varsayılan, ek)
# tür: float, int, bool, choice, str, table24
# ----------------------------------------------------------------------------------------------
SCHEMA = [
    # --- Simülasyon
    ("Simülasyon", "day_seq", "Gün dizisi (S1,S2,S3,OZEL)", "str", "S1",
     dict(tip="Virgülle ayrılmış gün tipleri. Örn: S1,S1,S1,S1,S1,S2,S2 = bir hafta. Kuyruk günler arasında taşınır.")),
    ("Simülasyon", "dt_min", "Zaman adımı Δt (dk)", "int", 5, dict(min=1, max=15)),
    ("Simülasyon", "seed", "Rastgele tohum", "int", 7, dict(min=0, max=10**6)),
    ("Simülasyon", "mc_runs", "Monte Carlo gün örneği sayısı", "int", 20, dict(min=2, max=500)),
    ("Simülasyon", "run_unc", "Strateji: Kontrolsüz", "bool", True, {}),
    ("Simülasyon", "run_dlm", "Strateji: DLM (eşit kısıntı)", "bool", True, {}),
    ("Simülasyon", "run_dlmp", "Strateji: Öncelikli DLM", "bool", False, {}),
    ("Simülasyon", "run_mpc0", "Strateji: MPC-0 (ön çalışma)", "bool", True, {}),
    ("Simülasyon", "run_mpc", "Strateji: MPC (önerilen)", "bool", True, {}),

    # --- İstasyon / şebeke
    ("İstasyon ve Şebeke", "arch", "Sistem mimarisi", "choice", "Ortak DC bara",
     dict(options=["Ortak DC bara", "AC bara (cihaz başına doğrultucu)"],
          tip="Ortak DC bara: şebeke → tek AFE → DC bara → DC/DC düşürücüler; PV doğrudan DC baraya.\n"
              "AC bara: her şarj cihazının kendi AC/DC doğrultucusu var; PV evirici ile AC baraya bağlı.")),
    ("İstasyon ve Şebeke", "p_grid_max", "Şebeke sınırı Pgrid,max (kW)", "float", 400.0, dict(min=10, max=5000, step=10)),
    ("İstasyon ve Şebeke", "sockets", "Soket güçleri (kW, virgüllü)", "str", "60,60,60,60,150,150",
     dict(tip="Her soketin DC/DC düşürücü gücü. Soket sayısı buradan belirlenir.")),
    ("İstasyon ve Şebeke", "queue_rule", "Kuyruk disiplini", "choice", "FIFO (önce gelen)",
     dict(options=["FIFO (önce gelen)", "En az enerji ihtiyacı önce (SJF)", "En düşük SoC önce"])),
    ("İstasyon ve Şebeke", "assign_rule", "Soket atama kuralı", "choice", "Güçlü araç → güçlü soket",
     dict(options=["Güçlü araç → güçlü soket", "İlk boş soket", "En güçlü boş soket"])),
    ("İstasyon ve Şebeke", "eta_afe", "η AFE", "float", 0.975, dict(min=0.8, max=1.0, step=0.005, dec=3)),
    ("İstasyon ve Şebeke", "eta_buck", "η düşürücü (buck)", "float", 0.98, dict(min=0.8, max=1.0, step=0.005, dec=3)),
    ("İstasyon ve Şebeke", "eta_mppt", "η MPPT yükseltici", "float", 0.98, dict(min=0.8, max=1.0, step=0.005, dec=3)),
    ("İstasyon ve Şebeke", "allow_export", "Şebekeye PV fazlası verilebilir", "bool", True,
     dict(tip="Kapalıysa PV fazlası kırpılır (curtailment).")),
    ("İstasyon ve Şebeke", "other_load_peak", "Trafodaki diğer yük tepe (kW)", "float", 0.0, dict(min=0, max=5000, step=10,
     tip="Aynı dağıtım trafosundan beslenen diğer yükler. Sadece trafo ısıl modelini etkiler.")),
    ("İstasyon ve Şebeke", "other_load_profile", "Diğer yük profili", "choice", "Konut",
     dict(options=["Konut", "Ticari", "Sabit"])),

    # --- PV
    ("PV", "pv_enable", "PV etkin", "bool", True, {}),
    ("PV", "pv_kwp", "PV kurulu güç PSTC (kWp)", "float", 150.0, dict(min=0, max=5000, step=10)),
    ("PV", "season", "Mevsim ön ayarı", "choice", "Yaz",
     dict(options=["Yaz", "İlkbahar/Sonbahar", "Kış", "Özel"],
          tip="Seçince Gmax, gün doğumu/batımı ve sıcaklık alanları doldurulur.")),
    ("PV", "sky", "Gök durumu", "choice", "Açık",
     dict(options=["Açık", "Parçalı bulutlu", "Çok bulutlu/kapalı"])),
    ("PV", "g_max", "Öğle ışınımı Gmax (W/m²)", "float", 900.0, dict(min=0, max=1200, step=10)),
    ("PV", "t_rise", "Gün doğumu (saat)", "float", 5.6, dict(min=3, max=10, step=0.1, dec=1)),
    ("PV", "t_set", "Gün batımı (saat)", "float", 20.4, dict(min=14, max=22, step=0.1, dec=1)),
    ("PV", "tamb_mean", "Ortalama ortam sıcaklığı (°C)", "float", 24.0, dict(min=-20, max=45, step=1, dec=1)),
    ("PV", "tamb_amp", "Günlük sıcaklık genliği (°C)", "float", 7.0, dict(min=0, max=20, step=0.5, dec=1)),
    ("PV", "noct", "NOCT (°C)", "float", 45.0, dict(min=35, max=55, step=1, dec=1)),
    ("PV", "gamma", "Sıcaklık katsayısı γ (1/°C)", "float", 0.0038, dict(min=0, max=0.01, step=0.0001, dec=4)),
    ("PV", "pv_fc_nrmse", "PV tahmin hatası nRMSE (%)", "float", 8.0, dict(min=0, max=50, step=1, dec=1,
     tip="Tepe PV gücüne göre normalize. MPC ufkunda kullanılan tahmin bu kadar hatalı.")),

    # --- Talep
    ("Talep", "demand_scale", "Genel talep ölçeği (×)", "float", 1.0, dict(min=0.1, max=10, step=0.1, dec=2)),
    ("Talep", "kappa", "Bayram talep çarpanı κ (S3 = κ·S1)", "float", 2.3, dict(min=1.0, max=5.0, step=0.1, dec=2)),
    ("Talep", "night_factor", "Gece (00–06) talep katsayısı", "float", 0.35, dict(min=0, max=1, step=0.05, dec=2)),
    ("Talep", "arr_end_h", "Son geliş saati (gün içi)", "float", 22.5, dict(min=1, max=24, step=0.5, dec=1)),
    ("Talep", "custom_profile", "ÖZEL profil λ (araç/saat, 24 değer)", "table24",
     [0.3, 0.2, 0.2, 0.2, 0.3, 0.5, 1.0, 2.0, 3.5, 3.0, 2.5, 2.5, 3.0, 3.0, 2.5, 2.5, 3.0, 4.0, 4.5, 4.0, 3.0, 2.0, 1.0, 0.5], {}),
    ("Talep", "soc_mu", "Başlangıç SoC ort. (S1/S2/ÖZEL)", "float", 0.28, dict(min=0.0, max=0.9, step=0.01, dec=2)),
    ("Talep", "soc_sd", "Başlangıç SoC std. (S1/S2/ÖZEL)", "float", 0.10, dict(min=0.0, max=0.5, step=0.01, dec=2)),
    ("Talep", "soc_mu_s3", "Başlangıç SoC ort. (S3)", "float", 0.15, dict(min=0.0, max=0.9, step=0.01, dec=2)),
    ("Talep", "soc_sd_s3", "Başlangıç SoC std. (S3)", "float", 0.05, dict(min=0.0, max=0.5, step=0.01, dec=2)),
    ("Talep", "cap_min", "Batarya kapasitesi min (kWh)", "float", 55.0, dict(min=10, max=200, step=1, dec=0)),
    ("Talep", "cap_max", "Batarya kapasitesi maks (kWh)", "float", 95.0, dict(min=10, max=250, step=1, dec=0)),
    ("Talep", "pveh_classes", "Araç kabul güç sınıfları (kW)", "str", "50,100,150,200", {}),
    ("Talep", "pveh_probs", "Sınıf olasılıkları", "str", "0.15,0.35,0.30,0.20", {}),
    ("Talep", "soc_target", "Ayrılma (hedef) SoC ort.", "float", 0.90, dict(min=0.3, max=1.0, step=0.01, dec=2)),
    ("Talep", "soc_target_sd", "Hedef SoC std.", "float", 0.0, dict(min=0, max=0.2, step=0.01, dec=2)),
    ("Talep", "soc_tol", "Ayrılma toleransı (SoC)", "float", 0.005, dict(min=0.0, max=0.05, step=0.001, dec=3,
     tip="Araç SoC ≥ hedef − tolerans olunca ayrılır (CV kuyruğunda sonsuz yaklaşmayı önler).")),
    ("Talep", "max_stay_min", "Azami soket süresi (dk, 0=yok)", "float", 0.0, dict(min=0, max=600, step=5, dec=0)),
    ("Talep", "balk_queue", "Vazgeçme: kuyruk ≥ N ise gelmez (0=kapalı)", "int", 0, dict(min=0, max=100)),
    ("Talep", "renege_min", "Kuyruktan ayrılma süresi (dk, 0=kapalı)", "float", 0.0, dict(min=0, max=600, step=5, dec=0)),
    ("Talep", "dem_fc_nrmse", "Talep tahmini hatası nRMSE (%)", "float", 10.0, dict(min=0, max=100, step=1, dec=1)),

    # --- Araç bataryası
    ("Araç Bataryası", "eta_chg", "Şarj verimi ηchg", "float", 0.95, dict(min=0.8, max=1.0, step=0.005, dec=3)),
    ("Araç Bataryası", "soc_th", "CC→CV eşiği SoCth", "float", 0.80, dict(min=0.5, max=0.99, step=0.01, dec=2)),
    ("Araç Bataryası", "soc_th_sd", "SoCth araçlar arası std.", "float", 0.0, dict(min=0, max=0.1, step=0.005, dec=3)),
    ("Araç Bataryası", "alpha", "CV azalma katsayısı α", "float", 12.0, dict(min=1, max=50, step=0.5, dec=1)),

    # --- MPC
    ("MPC ve Kurallar", "np_h", "Ufuk Np (adım)", "int", 12, dict(min=1, max=48)),
    ("MPC ve Kurallar", "w1", "ω1 şebeke gücü", "float", 1.0, dict(min=0, max=1000, step=0.1, dec=3)),
    ("MPC ve Kurallar", "w2", "ω2 güç açığı (aciliyetli)", "float", 10.0, dict(min=0, max=1000, step=1, dec=3)),
    ("MPC ve Kurallar", "w3", "ω3 güç değişimi", "float", 0.05, dict(min=0, max=100, step=0.01, dec=3)),
    ("MPC ve Kurallar", "w4", "ω4 karşılanmamış enerji Êq", "float", 1.0, dict(min=0, max=1000, step=0.5, dec=3)),
    ("MPC ve Kurallar", "p_ref", "Pref (kW)", "float", 150.0, dict(min=1, max=1000, step=10)),
    ("MPC ve Kurallar", "e_ref", "Eref (kWh)", "float", 300.0, dict(min=1, max=5000, step=10)),
    ("MPC ve Kurallar", "grid_margin", "Tahmin güvenlik payı (% sınır)", "float", 0.0, dict(min=0, max=30, step=0.5, dec=1,
     tip="Ufkun ileri adımlarında sınırı bu kadar düşürür (adım 0 ölçülen PV ile tam sınır).")),
    ("MPC ve Kurallar", "rule_rho", "Kural: tahmini ρ < eşik → ω1 değişir", "bool", True, {}),
    ("MPC ve Kurallar", "rho_thr", "ρ eşiği", "float", 0.5, dict(min=0, max=2, step=0.05, dec=2)),
    ("MPC ve Kurallar", "w1_low", "Düşük ρ'da ω1", "float", 0.0, dict(min=0, max=1000, step=0.1, dec=3)),
    ("MPC ve Kurallar", "rule_queue", "Kural: kuyruk ≥ N → ω1 = 0", "bool", True, {}),
    ("MPC ve Kurallar", "q_thr", "Kuyruk eşiği N", "int", 1, dict(min=1, max=100)),
    ("MPC ve Kurallar", "rule_temp", "Kural: trafo sıcak → sınır düşürülür", "bool", False, {}),
    ("MPC ve Kurallar", "temp_thr", "Sıcak nokta eşiği (°C)", "float", 98.0, dict(min=50, max=160, step=1, dec=0)),
    ("MPC ve Kurallar", "temp_derate", "Sıcakken sınır (% Pgrid,max)", "float", 85.0, dict(min=10, max=100, step=1, dec=0)),
    ("MPC ve Kurallar", "temp_with_queue", "Isıl kural kuyruk varken de uygulansın", "bool", False, {}),
    ("MPC ve Kurallar", "dlmp_rule", "Öncelikli DLM sırası", "choice", "En düşük SoC önce",
     dict(options=["En düşük SoC önce", "Önce gelen önce", "En yüksek güç önce"])),

    # --- Trafo
    ("Trafo Isıl Modeli", "tr_kva", "Trafo gücü (kVA)", "float", 400.0, dict(min=10, max=10000, step=10)),
    ("Trafo Isıl Modeli", "tr_dtheta_or", "Δθor nominal üst yağ artışı (K)", "float", 60.0, dict(min=20, max=80, step=1, dec=0)),
    ("Trafo Isıl Modeli", "tr_hgr", "Hgr sıcak nokta gradyanı (K)", "float", 23.0, dict(min=5, max=40, step=1, dec=0)),
    ("Trafo Isıl Modeli", "tr_R", "Kayıp oranı R (yük/boşta)", "float", 5.0, dict(min=1, max=15, step=0.5, dec=1)),
    ("Trafo Isıl Modeli", "tr_x", "Yağ üssü x", "float", 0.8, dict(min=0.5, max=1.2, step=0.05, dec=2)),
    ("Trafo Isıl Modeli", "tr_y", "Sargı üssü y", "float", 1.6, dict(min=1.0, max=2.5, step=0.05, dec=2)),
    ("Trafo Isıl Modeli", "tr_tau_o", "Yağ zaman sabiti τo (dk)", "float", 180.0, dict(min=10, max=600, step=10, dec=0)),
    ("Trafo Isıl Modeli", "tr_tau_w", "Sargı zaman sabiti τw (dk)", "float", 4.0, dict(min=1, max=30, step=1, dec=0)),

    # --- BESS
    ("Sabit Batarya (BESS)", "bess_kwh", "Kapasite (kWh, 0=yok)", "float", 0.0, dict(min=0, max=10000, step=10, dec=0)),
    ("Sabit Batarya (BESS)", "bess_kw", "Güç (kW)", "float", 100.0, dict(min=0, max=5000, step=10, dec=0)),
    ("Sabit Batarya (BESS)", "bess_eta", "Tek yön verim", "float", 0.95, dict(min=0.7, max=1.0, step=0.005, dec=3)),
    ("Sabit Batarya (BESS)", "bess_soc_min", "SoC min", "float", 0.10, dict(min=0, max=0.5, step=0.05, dec=2)),
    ("Sabit Batarya (BESS)", "bess_soc_max", "SoC maks", "float", 0.90, dict(min=0.5, max=1.0, step=0.05, dec=2)),
    ("Sabit Batarya (BESS)", "bess_soc0", "Başlangıç SoC", "float", 0.50, dict(min=0, max=1, step=0.05, dec=2)),
    ("Sabit Batarya (BESS)", "bess_thr", "Deşarj eşiği şebeke gücü (kW, 0=sınır)", "float", 0.0, dict(min=0, max=5000, step=10, dec=0,
     tip="Şebeke gücü bu değeri aşınca batarya deşarj olur (tepe tıraşlama).")),
    ("Sabit Batarya (BESS)", "bess_pv_charge", "PV fazlasıyla şarj", "bool", True, {}),
    ("Sabit Batarya (BESS)", "bess_night_charge", "Gece tarifesinde şebekeden şarj", "bool", False, {}),
    ("Sabit Batarya (BESS)", "bess_night_kw", "Gece şarj gücü (kW)", "float", 50.0, dict(min=0, max=5000, step=10, dec=0)),

    # --- Tarife
    ("Tarife ve Ekonomi", "price_day", "Gündüz 06–17 (TL/kWh)", "float", 3.5, dict(min=0, max=100, step=0.1, dec=2,
     tip="Örnek değerler; güncel EPDK tarifesiyle değiştirin.")),
    ("Tarife ve Ekonomi", "price_peak", "Puant 17–22 (TL/kWh)", "float", 5.5, dict(min=0, max=100, step=0.1, dec=2)),
    ("Tarife ve Ekonomi", "price_night", "Gece 22–06 (TL/kWh)", "float", 2.3, dict(min=0, max=100, step=0.1, dec=2)),
    ("Tarife ve Ekonomi", "price_export", "Şebekeye satış (TL/kWh)", "float", 2.0, dict(min=0, max=100, step=0.1, dec=2)),
    ("Tarife ve Ekonomi", "demand_charge", "Güç bedeli (TL/kW·ay)", "float", 0.0, dict(min=0, max=10000, step=10, dec=1)),
    ("Tarife ve Ekonomi", "sell_price", "Şarj satış fiyatı (TL/kWh)", "float", 12.0, dict(min=0, max=100, step=0.5, dec=2)),
    ("Tarife ve Ekonomi", "eta_inv", "AC mimari: η PV evirici", "float", 0.97, dict(min=0.8, max=1.0, step=0.005, dec=3)),
    ("Tarife ve Ekonomi", "eta_rect", "AC mimari: η şarj doğrultucu", "float", 0.975, dict(min=0.8, max=1.0, step=0.005, dec=3)),

    # --- DC bara basamak testi
    ("DC Bara Testi", "dc_C_mF", "Bara kapasitesi Cdc (mF)", "float", 10.0, dict(min=0.1, max=200, step=0.5, dec=2)),
    ("DC Bara Testi", "dc_vref", "Vdc referans (V)", "float", 800.0, dict(min=100, max=1500, step=10, dec=0)),
    ("DC Bara Testi", "dc_vmin", "Bant alt (V)", "float", 760.0, dict(min=100, max=1500, step=10, dec=0)),
    ("DC Bara Testi", "dc_vmax", "Bant üst (V)", "float", 840.0, dict(min=100, max=1500, step=10, dec=0)),
    ("DC Bara Testi", "dc_kp", "Dış döngü Kp (kW/V)", "float", 3.0, dict(min=0, max=100, step=0.1, dec=2)),
    ("DC Bara Testi", "dc_ki", "Dış döngü Ki (kW/(V·s))", "float", 200.0, dict(min=0, max=10000, step=10, dec=1)),
    ("DC Bara Testi", "dc_tau_ms", "İç akım döngüsü τ (ms)", "float", 1.0, dict(min=0.05, max=50, step=0.1, dec=2)),
    ("DC Bara Testi", "dc_ff", "Yük ileri beslemesi (feedforward)", "bool", True, {}),
    ("DC Bara Testi", "dc_pafe_max", "AFE güç sınırı (kW, çift yön)", "float", 400.0, dict(min=1, max=5000, step=10, dec=0)),
    ("DC Bara Testi", "dc_load0", "Başlangıç şarj yükü (kW)", "float", 150.0, dict(min=0, max=5000, step=10, dec=0)),
    ("DC Bara Testi", "dc_load1", "Basamak sonrası şarj yükü (kW)", "float", 380.0, dict(min=0, max=5000, step=10, dec=0)),
    ("DC Bara Testi", "dc_t_load", "Yük basamağı anı (s)", "float", 0.10, dict(min=0, max=10, step=0.01, dec=3)),
    ("DC Bara Testi", "dc_pv0", "Başlangıç PV (kW)", "float", 120.0, dict(min=0, max=5000, step=10, dec=0)),
    ("DC Bara Testi", "dc_pv1", "Basamak sonrası PV (kW)", "float", 20.0, dict(min=0, max=5000, step=10, dec=0)),
    ("DC Bara Testi", "dc_t_pv", "PV basamağı anı (s)", "float", 0.30, dict(min=0, max=10, step=0.01, dec=3)),
    ("DC Bara Testi", "dc_tsim", "Simülasyon süresi (s)", "float", 0.50, dict(min=0.01, max=10, step=0.05, dec=3)),
]

SEASONS = {
    "Yaz": dict(g_max=900.0, t_rise=5.6, t_set=20.4, tamb_mean=24.0, tamb_amp=7.0),
    "İlkbahar/Sonbahar": dict(g_max=720.0, t_rise=6.6, t_set=19.0, tamb_mean=16.0, tamb_amp=6.0),
    "Kış": dict(g_max=480.0, t_rise=8.0, t_set=17.2, tamb_mean=7.0, tamb_amp=4.0),
}


def arch_factors(p):
    """(e_ev, e_g, e_pv): araç gücü → bara gücü böleni, bara → şebeke dönüşümü, PV → bara çarpanı."""
    if str(p.get("arch", "")).startswith("AC"):
        return p["eta_rect"] * p["eta_buck"], 1.0, p["eta_inv"]
    return p["eta_buck"], p["eta_afe"], 1.0


def defaults():
    return {k: (list(v) if isinstance(v, list) else v) for (_, k, _, _, v, _) in SCHEMA}


def parse_floats(s):
    return [float(x) for x in str(s).replace(";", ",").split(",") if str(x).strip()]


def selected_strategies(p):
    return [k for k, _ in STRATEGIES if p.get("run_" + k)]


# ----------------------------------------------------------------------------------------------
# Senaryo üretimi (strateji bağımsız: tüm stratejiler aynı gün örneğini görür)
# ----------------------------------------------------------------------------------------------
def _g(h, mu, s):
    return np.exp(-0.5 * ((h - mu) / s) ** 2)


def base_rate(kind, hod, p):
    if kind == "S1":
        lam = 0.6 + 4.0 * _g(hod, 9.0, 0.9) + 4.5 * _g(hod, 19.0, 1.3) + 1.2 * _g(hod, 13.5, 1.5)
    elif kind == "S2":
        lam = 0.6 + 5.0 * _g(hod, 14.0, 2.6)
    elif kind == "S3":
        lam = p["kappa"] * (0.6 + 4.0 * _g(hod, 9.0, 0.9) + 4.5 * _g(hod, 19.0, 1.3) + 1.2 * _g(hod, 13.5, 1.5))
    else:  # OZEL
        prof = np.asarray(p["custom_profile"], float)
        x = np.arange(24) + 0.5
        return np.interp(hod, np.r_[x[-1] - 24, x, x[0] + 24], np.r_[prof[-1], prof, prof[0]]) * p["demand_scale"]
    lam = lam.copy()
    lam[hod < 6] *= p["night_factor"]
    return lam * p["demand_scale"]


def smooth_noise(rng, n, win):
    e = rng.normal(0, 1, n + 2 * win)
    k = np.ones(win) / win
    e = np.convolve(e, k, mode="same")[win:win + n]
    sd = e.std()
    return e / sd if sd > 0 else e


class Scenario:
    """Bir gün dizisi örneği: zaman ekseni, PV, talep, araçlar, fiyat, diğer yük."""

    def __init__(self, p, seed):
        self.p = p
        self.seed = seed
        self.sessions = p.get("_sessions") or None
        if self.sessions:
            nd = max(1, int(math.ceil(max(e["t"] for e in self.sessions) / 24 + 1e-9)))
            self.days = ["VERI"] * nd
        else:
            self.days = [d.strip().upper() for d in str(p["day_seq"]).split(",") if d.strip()] or ["S1"]
            for d in self.days:
                if d not in ("S1", "S2", "S3", "OZEL", "ÖZEL"):
                    raise ValueError(f"Bilinmeyen gün tipi: {d}")
            self.days = ["OZEL" if d == "ÖZEL" else d for d in self.days]
        self.dt_min = int(p["dt_min"])
        self.dt = self.dt_min / 60.0
        self.spd = int(round(24 * 60 / self.dt_min))
        self.N = self.spd * len(self.days)
        self.T = np.arange(self.N) * self.dt
        self.hod = self.T % 24.0
        self.day_idx = (np.arange(self.N) // self.spd).astype(int)
        self._pv(np.random.default_rng(seed + 100))
        self._demand(np.random.default_rng(seed + 1))
        self._other()
        self._price()

    # ---- PV ----
    def _pv(self, rng):
        p = self.p
        hod = self.hod
        x = np.clip((hod - p["t_rise"]) / max(p["t_set"] - p["t_rise"], 0.1), 0, 1)
        G = p["g_max"] * np.sin(np.pi * x) ** 1.25
        G[(hod < p["t_rise"]) | (hod > p["t_set"])] = 0
        # gök durumu: Markov tipi bulut zayıflatması
        sky = p["sky"]
        if sky != "Açık":
            if sky == "Parçalı bulutlu":
                p_cloud, depth, mean_len = 0.35, (0.35, 0.8), 3
            else:
                p_cloud, depth, mean_len = 0.85, (0.55, 0.85), 8
            att = np.ones(self.N)
            k = 0
            while k < self.N:
                L = max(1, int(rng.exponential(mean_len)))
                if rng.uniform() < p_cloud:
                    att[k:k + L] = 1 - rng.uniform(*depth)
                k += L
            att = np.convolve(att, np.ones(2) / 2, mode="same")
            G = G * att
        Tamb = p["tamb_mean"] + p["tamb_amp"] * np.sin(np.pi * (hod - 9) / 12)
        Tcell = Tamb + (p["noct"] - 20) / 800 * G
        ser = p.get("_pv_series")
        if p["pv_enable"] and ser and len(ser.get("values", [])) > 1:
            v = np.asarray(ser["values"], float)
            ts = np.arange(len(v)) * float(ser["dt_h"])
            span = len(v) * float(ser["dt_h"])
            P = p["eta_mppt"] * np.clip(np.interp(self.T % span, ts, v), 0, None)
            P_nocorr = P.copy()
        elif p["pv_enable"] and p["pv_kwp"] > 0:
            P = p["eta_mppt"] * p["pv_kwp"] * G / 1000 * (1 - p["gamma"] * (Tcell - 25))
            P = np.clip(P, 0, None)
            P_nocorr = p["eta_mppt"] * p["pv_kwp"] * G / 1000
        else:
            P = np.zeros(self.N)
            P_nocorr = np.zeros(self.N)
        # tahmin: yumuşatılmış gürültü, gündüz RMS = nRMSE * tepe PV
        e = smooth_noise(rng, self.N, max(2, int(30 / self.dt_min)))
        day = P > 0
        scale = p["pv_fc_nrmse"] / 100.0 * (P.max() if P.max() > 0 else 0)
        Phat = np.clip(P + scale * e * day, 0, None)
        self.G, self.Tamb, self.Tcell, self.pv, self.pv_hat, self.pv_nocorr = G, Tamb, Tcell, P, Phat, P_nocorr

    # ---- Talep ----
    def _sessions_demand(self, rng):
        p = self.p
        classes = parse_floats(p["pveh_classes"]) or [150.0]
        probs = np.array(parse_floats(p["pveh_probs"]) or [1.0], float)
        if len(probs) != len(classes):
            probs = np.ones(len(classes))
        probs = probs / probs.sum()
        evs = []
        for s in sorted(self.sessions, key=lambda e: e["t"]):
            cap = s.get("cap")
            if cap is None or not np.isfinite(cap) or cap <= 0:
                cap = float(rng.uniform(p["cap_min"], max(p["cap_max"], p["cap_min"])))
            tgt = s.get("target")
            if tgt is None or not np.isfinite(tgt):
                tgt = p["soc_target"]
            tgt = float(np.clip(tgt, 0.1, 1.0))
            soc = s.get("soc")
            if (soc is None or not np.isfinite(soc)) and s.get("energy") is not None and np.isfinite(s["energy"]):
                soc = tgt - s["energy"] / cap
            if soc is None or not np.isfinite(soc):
                soc = float(rng.normal(p["soc_mu"], p["soc_sd"]))
            soc = float(np.clip(soc, 0.0, max(tgt - 0.01, 0.0)))
            pv_ = s.get("pveh")
            if pv_ is None or not np.isfinite(pv_) or pv_ <= 0:
                pv_ = float(rng.choice(classes, p=probs))
            evs.append(dict(id=len(evs) + 1, t=float(s["t"]), cap=float(cap), soc=soc, target=tgt, pveh=float(pv_),
                            soc_th=float(np.clip(rng.normal(p["soc_th"], p["soc_th_sd"]), 0.3, 0.99)), day="VERI"))
        self.evs = evs
        # tarihsel saatlik geliş profili (tüm günlerin ortalaması) = talep tahmini
        nd = len(self.days)
        cnt = np.zeros(24)
        for e in evs:
            cnt[int(e["t"] % 24)] += 1
        prof = cnt / nd
        x = np.arange(24) + 0.5
        self.lam = np.interp(self.hod, np.r_[x[-1] - 24, x, x[0] + 24], np.r_[prof[-1], prof, prof[0]])
        e = smooth_noise(np.random.default_rng(self.seed + 200), self.N, max(2, int(60 / self.dt_min)))
        self.lam_hat = np.clip(self.lam * (1 + p["dem_fc_nrmse"] / 100.0 * e), 0, None)
        self.e_per_arrival = float(np.mean([e["cap"] * max(e["target"] - e["soc"], 0) for e in evs])) if evs else 30.0

    def _demand(self, rng):
        p = self.p
        if self.sessions:
            return self._sessions_demand(rng)
        lam = np.zeros(self.N)
        for d, kind in enumerate(self.days):
            sl = slice(d * self.spd, (d + 1) * self.spd)
            lam[sl] = base_rate(kind, self.hod[sl], p)
        self.lam = lam
        e = smooth_noise(np.random.default_rng(self.seed + 200), self.N, max(2, int(60 / self.dt_min)))
        self.lam_hat = np.clip(lam * (1 + p["dem_fc_nrmse"] / 100.0 * e), 0, None)
        classes = parse_floats(p["pveh_classes"]) or [150.0]
        probs = np.array(parse_floats(p["pveh_probs"]) or [1.0], float)
        if len(probs) != len(classes):
            probs = np.ones(len(classes))
        probs = probs / probs.sum()
        lam_max = max(lam.max(), 1e-9)
        Tend = self.N * self.dt
        t, evs = 0.0, []
        while True:  # Lewis-Shedler thinning
            t += rng.exponential(1 / lam_max)
            if t >= Tend:
                break
            if (t % 24.0) > p["arr_end_h"]:
                continue
            if rng.uniform() < np.interp(t, self.T, lam) / lam_max:
                kind = self.days[min(int(t // 24), len(self.days) - 1)]
                mu, sd = (p["soc_mu_s3"], p["soc_sd_s3"]) if kind == "S3" else (p["soc_mu"], p["soc_sd"])
                tgt = float(np.clip(rng.normal(p["soc_target"], p["soc_target_sd"]), 0.2, 1.0))
                soc0 = float(np.clip(rng.normal(mu, sd), 0.03, max(tgt - 0.05, 0.04)))
                evs.append(dict(id=len(evs) + 1, t=t, cap=float(rng.uniform(p["cap_min"], max(p["cap_max"], p["cap_min"]))),
                                soc=soc0, target=tgt, pveh=float(rng.choice(classes, p=probs)),
                                soc_th=float(np.clip(rng.normal(p["soc_th"], p["soc_th_sd"]), 0.3, 0.99)), day=kind))
        self.evs = evs
        # tahmini geliş başına enerji ihtiyacı (batarya tarafı)
        mu_all = np.mean([e["cap"] * max(e["target"] - e["soc"], 0) for e in evs]) if evs else \
            0.5 * (p["cap_min"] + p["cap_max"]) * (p["soc_target"] - p["soc_mu"])
        self.e_per_arrival = float(mu_all)

    def _other(self):
        p = self.p
        h = self.hod
        prof = p["other_load_profile"]
        if prof == "Konut":
            f = 0.35 + 0.30 * _g(h, 8, 1.5) + 0.65 * _g(h, 20.5, 2.0)
        elif prof == "Ticari":
            f = 0.25 + 0.75 * _g(h, 13, 3.5)
        else:
            f = np.ones(self.N)
        f = f / f.max()
        self.other = p["other_load_peak"] * f

    def _price(self):
        p = self.p
        h = self.hod
        pr = np.where((h >= 6) & (h < 17), p["price_day"], np.where((h >= 17) & (h < 22), p["price_peak"], p["price_night"]))
        self.price = pr
        self.night = (h >= 22) | (h < 6)


# ----------------------------------------------------------------------------------------------
# CC-CV
# ----------------------------------------------------------------------------------------------
def pbms(soc, pnom, soc_th, alpha):
    soc = np.asarray(soc, float)
    return np.where(soc < soc_th, pnom, pnom * np.exp(-alpha * (soc - soc_th)))


def ideal_duration_h(soc, target, cap, pnom, soc_th, alpha, eta, dt, tol=1e-6):
    """Kısıtsız (tam güç) şarjda soketteki süre (saat), aynı ayrık modelle."""
    t = 0.0
    for _ in range(100000):
        if soc >= target - max(tol, 1e-6):
            break
        u = min(float(pbms(soc, pnom, soc_th, alpha)), (target - soc) * cap / (eta * dt))
        soc = min(1.0, soc + eta * dt * u / cap)
        t += dt
        if u < 1e-6:
            break
    return t


# ----------------------------------------------------------------------------------------------
# MPC (OSQP, sabit seyreklik yapısı, her adımda güncelleme)
# ----------------------------------------------------------------------------------------------
class MPC:
    def __init__(self, p, M, use_w4=True):
        self.p = p
        self.M = M
        self.Np = int(p["np_h"])
        self.use_w4 = use_w4
        self.dt = p["dt_min"] / 60.0
        self.nP = M * self.Np
        self.n = self.nP + self.Np
        self.solver = None
        self.fails = 0
        self.solve_ms = []
        M, Np, nP, n = self.M, self.Np, self.nP, self.n
        pref, eref = p["p_ref"], p["e_ref"]
        # sabit kısımlar
        D = sp.lil_matrix((nP, nP))
        for j in range(Np):
            for i in range(M):
                r = j * M + i
                D[r, r] = 1.0
                if j > 0:
                    D[r, (j - 1) * M + i] = -1.0
        self.D = D.tocsc()
        L = np.zeros((Np, nP))
        for j in range(Np):
            L[j, :(j + 1) * M] = p["eta_chg"] * self.dt
        self.L = L
        w4 = p["w4"] if use_w4 else 0.0
        Pc = 2 * p["w3"] / pref ** 2 * (self.D.T @ self.D).toarray() + 2 * w4 / eref ** 2 * (L.T @ L)
        Pfull = np.zeros((n, n))
        Pfull[:nP, :nP] = Pc
        Pfull += 1e-9 * np.eye(n)
        self.Pconst = Pfull
        mask = np.triu((np.abs(Pfull) > 0) | np.eye(n, dtype=bool))
        r0, c0 = np.nonzero(mask)
        tmpl = sp.csc_matrix((np.ones(len(r0)), (r0, c0)), shape=(n, n))
        tmpl.sort_indices()
        self.indices, self.indptr = tmpl.indices.copy(), tmpl.indptr.copy()
        self.rows = self.indices
        self.cols = np.repeat(np.arange(n), np.diff(self.indptr))
        # A matrisi: [I_nP 0; C (Np x n); [0 I_Np]]
        eb, ea, _ = arch_factors(p)
        A = sp.lil_matrix((nP + 2 * Np, n))
        for r in range(nP):
            A[r, r] = 1.0
        for j in range(Np):
            for i in range(M):
                A[nP + j, j * M + i] = -1.0 / (eb * ea)
            A[nP + j, nP + j] = 1.0
            A[nP + Np + j, nP + j] = 1.0
        self.A = A.tocsc()

    def _P(self, diag):
        Pm = self.Pconst.copy()
        Pm[np.arange(self.n), np.arange(self.n)] += diag
        data = Pm[self.rows, self.cols]
        return sp.csc_matrix((data, self.indices, self.indptr), shape=(self.n, self.n)), data

    def solve(self, U, beta, prev, pv_hat, bess_dc, plim, w1, E0, Egel):
        p = self.p
        M, Np, nP, n = self.M, self.Np, self.nP, self.n
        pref, eref = p["p_ref"], p["e_ref"]
        w2, w3 = p["w2"], p["w3"]
        w4 = p["w4"] if self.use_w4 else 0.0
        Uv = U.T.reshape(-1)          # j*M+i
        bv = beta.T.reshape(-1)
        diag = np.zeros(n)
        diag[:nP] = 2 * w2 * bv / pref ** 2
        diag[nP:] = 2 * w1 / p["p_grid_max"] ** 2
        q = np.zeros(n)
        q[:nP] = -2 * w2 * bv * Uv / pref ** 2
        c = np.zeros(nP)
        c[:M] = prev
        q[:nP] += -2 * w3 / pref ** 2 * (self.D.T @ c)
        if w4 > 0:
            a = E0 + np.cumsum(Egel)
            q[:nP] += -2 * w4 / eref ** 2 * (self.L.T @ a)
        _, ea, epv = arch_factors(p)
        l = np.r_[np.zeros(nP), -(pv_hat * epv + bess_dc) / ea, np.zeros(Np)]
        u = np.r_[Uv, np.full(Np, np.inf), plim]
        Pm, data = self._P(diag)
        t0 = time.perf_counter()
        try:
            if self.solver is None:
                self.solver = osqp.OSQP()
                self.solver.setup(Pm, q, self.A, l, u, verbose=False, eps_abs=1e-4, eps_rel=1e-4,
                                  max_iter=10000, polishing=True, warm_starting=True)
            else:
                self.solver.update(Px=data, q=q, l=l, u=u)
            res = self.solver.solve()
            ok = res.x is not None and np.all(np.isfinite(res.x)) and str(res.info.status).lower().startswith("solved")
        except Exception:
            ok = False
            self.solver = None
        self.solve_ms.append((time.perf_counter() - t0) * 1000)
        if not ok:
            self.fails += 1
            return None
        return res.x[:nP].reshape(Np, M).T


# ----------------------------------------------------------------------------------------------
# Trafo ısıl modeli (IEC 60076-7, üstel ayrıklaştırma)
# ----------------------------------------------------------------------------------------------
class Transformer:
    def __init__(self, p, dt_h, K0=0.3, amb0=20.0):
        self.p = p
        self.dt_min = dt_h * 60
        self.do = self._do_u(K0)
        self.dh = self._dh_u(K0)

    def _do_u(self, K):
        p = self.p
        return p["tr_dtheta_or"] * ((1 + p["tr_R"] * K ** 2) / (1 + p["tr_R"])) ** p["tr_x"]

    def _dh_u(self, K):
        return self.p["tr_hgr"] * K ** self.p["tr_y"]

    def step(self, S_kva, amb):
        p = self.p
        K = S_kva / max(p["tr_kva"], 1e-6)
        ao = 1 - math.exp(-self.dt_min / p["tr_tau_o"])
        aw = 1 - math.exp(-self.dt_min / p["tr_tau_w"])
        self.do += ao * (self._do_u(K) - self.do)
        self.dh += aw * (self._dh_u(K) - self.dh)
        th = amb + self.do + self.dh
        V = 2.0 ** ((th - 98.0) / 6.0)
        return amb + self.do, th, V, K


# ----------------------------------------------------------------------------------------------
# Tek strateji simülasyonu
# ----------------------------------------------------------------------------------------------
def simulate(scn: Scenario, strategy, progress=None):
    p = scn.p
    N, dt = scn.N, scn.dt
    sock = np.array(parse_floats(p["sockets"]) or [60.0], float)
    M = len(sock)
    eb, ea, epv = arch_factors(p)
    ec = p["eta_chg"]
    alpha = p["alpha"]
    pmax_nom = p["p_grid_max"]
    use_mpc = strategy in ("mpc", "mpc0")
    mpc = MPC(p, M, use_w4=(strategy == "mpc")) if (use_mpc and HAVE_OSQP) else None
    Np = int(p["np_h"])
    tr = Transformer(p, dt, K0=(scn.other[0] / max(p["tr_kva"], 1)))

    # BESS
    bE = p["bess_kwh"]
    has_bess = bE > 0 and p["bess_kw"] > 0
    b_soc = p["bess_soc0"]
    beta_b = p["bess_eta"]
    bthr = p["bess_thr"] if p["bess_thr"] > 0 else pmax_nom

    queue, sock_ev = [], [None] * M
    soc = np.zeros(M); cap = np.ones(M); pnom = np.zeros(M); prev = np.zeros(M)
    tgt = np.ones(M); sth = np.full(M, p["soc_th"])
    arr_idx = 0
    evs = scn.evs
    records = []
    stay_hist = []
    keys = ["pgrid", "pev", "pv", "pv_used", "export", "curtail", "nq", "nact", "plim", "bess_soc", "bess_p",
            "theta_o", "theta_h", "aging", "K", "w1", "eq", "cost", "sock_p", "ub_sum"]
    log = {k: np.zeros(N) for k in keys}
    log["sock_p"] = np.zeros((N, M))
    log["pv"] = scn.pv.copy()
    gantt = []  # (socket, t_start, t_end, ev_id, pveh)

    def close_ev(i, k, status):
        e = sock_ev[i]
        t_end = scn.T[k] + dt
        stay = t_end - e["t_start"]
        ideal = ideal_duration_h(e["soc"], e["target"], e["cap"], min(sock[i], e["pveh"]), e["soc_th"], alpha, ec, dt, p["soc_tol"])
        records.append(dict(id=e["id"], gun=e["day"], gelis=e["t"], baslangic=e["t_start"], bitis=t_end, soket=i + 1,
                            soket_kw=sock[i], arac_kw=e["pveh"], kapasite=e["cap"], soc0=e["soc"], soc_son=soc[i],
                            hedef=e["target"], enerji=(soc[i] - e["soc"]) * e["cap"], bekleme_dk=(e["t_start"] - e["t"]) * 60,
                            kalma_dk=stay * 60, ideal_dk=ideal * 60, ek_dk=(stay - ideal) * 60, durum=status))
        gantt.append((i, e["t_start"], t_end, e["id"], e["pveh"], status))
        if status == "tamamlandı":
            stay_hist.append(stay)
        sock_ev[i] = None

    def leave_queue(e, k, status):
        records.append(dict(id=e["id"], gun=e["day"], gelis=e["t"], baslangic=np.nan, bitis=scn.T[k], soket=0, soket_kw=0,
                            arac_kw=e["pveh"], kapasite=e["cap"], soc0=e["soc"], soc_son=e["soc"], hedef=e["target"],
                            enerji=0.0, bekleme_dk=(scn.T[k] - e["t"]) * 60, kalma_dk=np.nan, ideal_dk=np.nan, ek_dk=np.nan,
                            durum=status))

    qrule = p["queue_rule"]
    arule = p["assign_rule"]
    for k in range(N):
        tk = scn.T[k]
        # 1) gelişler
        while arr_idx < len(evs) and evs[arr_idx]["t"] <= tk:
            e = evs[arr_idx]; arr_idx += 1
            if p["balk_queue"] > 0 and len(queue) >= p["balk_queue"]:
                records.append(dict(id=e["id"], gun=e["day"], gelis=e["t"], baslangic=np.nan, bitis=e["t"], soket=0,
                                    soket_kw=0, arac_kw=e["pveh"], kapasite=e["cap"], soc0=e["soc"], soc_son=e["soc"],
                                    hedef=e["target"], enerji=0.0, bekleme_dk=0.0, kalma_dk=np.nan, ideal_dk=np.nan,
                                    ek_dk=np.nan, durum="vazgeçti (kuyruk uzun)"))
            else:
                queue.append(e)
        # 2) kuyruktan ayrılma
        if p["renege_min"] > 0:
            for e in list(queue):
                if (tk - e["t"]) * 60 >= p["renege_min"]:
                    queue.remove(e); leave_queue(e, k, "kuyruktan ayrıldı")
        # 3) kuyruk sırası + soket ataması
        if qrule.startswith("En az"):
            queue.sort(key=lambda e: e["cap"] * (e["target"] - e["soc"]))
        elif qrule.startswith("En düşük"):
            queue.sort(key=lambda e: e["soc"])
        for e in list(queue):
            free = [i for i in range(M) if sock_ev[i] is None]
            if not free:
                break
            if arule.startswith("Güçlü"):
                hi = sorted(free, key=lambda i: -sock[i]); lo = sorted(free, key=lambda i: sock[i])
                i = hi[0] if e["pveh"] > sock.min() else lo[0]
            elif arule.startswith("İlk"):
                i = free[0]
            else:
                i = sorted(free, key=lambda i: -sock[i])[0]
            sock_ev[i] = dict(e, t_start=tk)
            soc[i] = e["soc"]; cap[i] = e["cap"]; tgt[i] = e["target"]; sth[i] = e["soc_th"]
            pnom[i] = min(sock[i], e["pveh"]); prev[i] = 0.0
            queue.remove(e)
        act = np.array([s is not None for s in sock_ev])
        rem_e = np.where(act, np.maximum(tgt - soc, 0) * cap, 0.0)
        ub = np.where(act, np.minimum(pbms(soc, pnom, sth, alpha), rem_e / (ec * dt)), 0.0)

        # 4) sınır ve BESS kullanılabilirliği
        plim = pmax_nom
        w1_eff = p["w1"]
        if strategy == "mpc":
            if p["rule_rho"]:
                idx = np.minimum(np.arange(k, k + Np), N - 1)
                stay_est = np.mean(stay_hist[-20:]) if stay_hist else 40 / 60
                rho = scn.lam_hat[idx].mean() * stay_est / M
                if rho < p["rho_thr"]:
                    w1_eff = p["w1_low"]
            if p["rule_queue"] and len(queue) >= p["q_thr"]:
                w1_eff = 0.0
            if p["rule_temp"] and k > 0 and log["theta_h"][k - 1] >= p["temp_thr"] and (p["temp_with_queue"] or len(queue) == 0):
                plim = pmax_nom * p["temp_derate"] / 100.0
        b_dis_avail = 0.0
        if has_bess:
            b_dis_avail = min(p["bess_kw"], max(b_soc - p["bess_soc_min"], 0) * bE * beta_b / dt)
        pv_raw = scn.pv[k]
        pv_k = pv_raw * epv                                 # PV'nin baraya ulaşan gücü
        allowed = (plim * ea + pv_k + b_dis_avail) * eb    # araçlara verilebilecek toplam güç

        # 5) strateji
        if strategy == "unc":
            P = ub.copy()
        elif strategy == "dlm" or (use_mpc and mpc is None):
            P = ub.copy()
            if P.sum() > allowed:
                P *= max(allowed, 0) / P.sum()
        elif strategy == "dlmp":
            P = np.zeros(M)
            ids = [i for i in range(M) if act[i]]
            r = p["dlmp_rule"]
            if r.startswith("En düşük"):
                ids.sort(key=lambda i: soc[i])
            elif r.startswith("Önce"):
                ids.sort(key=lambda i: sock_ev[i]["t"])
            else:
                ids.sort(key=lambda i: -ub[i])
            rem = max(allowed, 0)
            for i in ids:
                P[i] = min(ub[i], rem); rem -= P[i]
        else:
            U = np.zeros((M, Np)); B = np.zeros((M, Np)); s = soc.copy()
            for j in range(Np):
                remj = np.where(act, np.maximum(tgt - s, 0) * cap, 0)
                U[:, j] = np.where(act, np.minimum(pbms(s, pnom, sth, alpha), remj / (ec * dt)), 0)
                B[:, j] = np.where(act, 1 - s, 0)
                s = np.minimum(1, s + ec * dt * U[:, j] / cap)
            idx = np.minimum(np.arange(k, k + Np), N - 1)
            ph = scn.pv_hat[idx].copy(); ph[0] = pv_raw
            bd = np.full(Np, 0.0)
            if has_bess:
                bd[:] = min(p["bess_kw"], max(b_soc - p["bess_soc_min"], 0) * bE * beta_b / (Np * dt))
                bd[0] = b_dis_avail
            pl = np.full(Np, plim * (1 - p["grid_margin"] / 100.0)); pl[0] = plim
            E0 = rem_e.sum() + sum(max(e["target"] - e["soc"], 0) * e["cap"] for e in queue)
            Egel = scn.lam_hat[idx] * dt * scn.e_per_arrival
            sol = mpc.solve(U, B, prev, ph, bd, pl, w1_eff, E0, Egel)
            if sol is None:
                P = ub.copy()
                if P.sum() > allowed:
                    P *= max(allowed, 0) / P.sum()
            else:
                P = np.clip(sol[:, 0], 0, ub)
            if P.sum() > allowed:  # güvenlik katmanı
                P *= max(allowed, 0) / P.sum()

        # 6) DC bara dengesi + BESS
        net = P.sum() / eb - pv_k        # DC tarafında şebeke/BESS'ten gereken güç
        bp = 0.0                          # + deşarj, - şarj (DC)
        if has_bess:
            g_before = net / ea if net > 0 else net * ea
            if net > 0 and g_before > bthr:
                d = min(b_dis_avail, (g_before - bthr) * ea)
                bp += d; net -= d
            elif net < 0 and p["bess_pv_charge"]:
                c_av = min(p["bess_kw"], max(p["bess_soc_max"] - b_soc, 0) * bE / (beta_b * dt))
                c = min(c_av, -net); bp -= c; net += c
            if p["bess_night_charge"] and scn.night[k] and b_soc < p["bess_soc_max"] - 1e-6 and bp <= 0:
                room = max(plim - max(net, 0) / ea, 0) * ea
                c_av = min(p["bess_kw"] + bp, max(p["bess_soc_max"] - b_soc, 0) * bE / (beta_b * dt) + bp)
                c = max(min(p["bess_night_kw"], room, c_av), 0); bp -= c; net += c
            if bp > 0:
                b_soc -= bp * dt / beta_b / bE
            else:
                b_soc += -bp * dt * beta_b / bE
        curtail = 0.0
        if net >= 0:
            pg = net / ea
        else:
            if p["allow_export"]:
                pg = net * ea
            else:
                curtail = -net; pg = 0.0
        # 7) SoC güncelle ve ayrılışlar
        soc = np.where(act, np.minimum(1, soc + ec * dt * P / cap), soc)
        to, th, V, K = tr.step(abs(pg) + scn.other[k], scn.Tamb[k])
        L = log
        L["pgrid"][k] = pg; L["pev"][k] = P.sum(); L["export"][k] = max(-pg, 0); L["curtail"][k] = curtail / epv
        L["pv_used"][k] = pv_raw - (curtail + (max(-net, 0) if p["allow_export"] else 0)) / epv
        L["nq"][k] = len(queue); L["nact"][k] = act.sum(); L["plim"][k] = plim; L["bess_soc"][k] = b_soc
        L["bess_p"][k] = bp; L["theta_o"][k] = to; L["theta_h"][k] = th; L["aging"][k] = V; L["K"][k] = K
        L["w1"][k] = w1_eff if use_mpc else np.nan
        L["eq"][k] = rem_e.sum() + sum(max(e["target"] - e["soc"], 0) * e["cap"] for e in queue)
        L["cost"][k] = (max(pg, 0) * scn.price[k] - max(-pg, 0) * p["price_export"]) * dt
        L["sock_p"][k] = P; L["ub_sum"][k] = ub.sum()
        prev = P.copy()
        for i in range(M):
            if sock_ev[i] is None:
                continue
            if soc[i] >= tgt[i] - max(p["soc_tol"], 1e-6):
                close_ev(i, k, "tamamlandı")
            elif p["max_stay_min"] > 0 and (tk + dt - sock_ev[i]["t_start"]) * 60 >= p["max_stay_min"] - 1e-9:
                close_ev(i, k, "süre sınırı")
        if progress and (k % 24 == 0):
            progress(k / N)
    # simülasyon sonu
    for i in range(M):
        if sock_ev[i] is not None:
            close_ev(i, N - 1, "bitmedi (süre sonu)")
    for e in queue:
        leave_queue(e, N - 1, "kuyrukta kaldı (süre sonu)")
    # henüz gelmemiş araç olmaz (arr < Tend)
    records.sort(key=lambda r: r["id"])
    kpi = compute_kpi(scn, log, records, sock, strategy, mpc)
    return dict(strategy=strategy, log=log, records=records, gantt=gantt, kpi=kpi, M=M, sock=sock)


# ----------------------------------------------------------------------------------------------
# Ölçütler
# ----------------------------------------------------------------------------------------------
KPI_DEFS = [
    ("n_arr", "Gelen araç", "adet"),
    ("served", "Tamamlanan şarj", "adet"),
    ("service_pct", "Hizmet oranı", "%"),
    ("unfinished", "Bitmeyen / kuyrukta kalan", "adet"),
    ("balked", "Vazgeçen + kuyruktan ayrılan", "adet"),
    ("peak", "Şebeke tepe gücü", "kW"),
    ("psr", "Pik tıraşlama oranı (PSR, kontrolsüze göre)", "%"),
    ("over_min", "Sınır aşım süresi", "dk"),
    ("over_kwh", "Sınır üstü enerji", "kWh"),
    ("load_factor", "Yük faktörü (ort./tepe)", "-"),
    ("e_grid", "Şebekeden çekilen enerji", "kWh"),
    ("e_export", "Şebekeye verilen enerji", "kWh"),
    ("e_ev", "Araçlara verilen enerji", "kWh"),
    ("e_unmet", "Karşılanmayan enerji (hedefe göre)", "kWh"),
    ("e_pv", "PV üretimi", "kWh"),
    ("e_curt", "Kırpılan PV", "kWh"),
    ("scr", "PV öz tüketim oranı (SCR)", "%"),
    ("wait_mean", "Ort. kuyruk bekleme", "dk"),
    ("wait_p95", "Bekleme %95 yüzdelik", "dk"),
    ("wait_max", "En uzun bekleme", "dk"),
    ("stay_mean", "Ort. soketteki süre", "dk"),
    ("extra_mean", "Ort. ek şarj süresi (kısıtsıza göre)", "dk"),
    ("sys_mean", "Ort. istasyonda toplam süre", "dk"),
    ("q_max", "En uzun kuyruk", "araç"),
    ("q_mean", "Ort. kuyruk", "araç"),
    ("util", "Soket doluluğu", "%"),
    ("little_L", "Little: ort. dolu soket (ölçülen)", "soket"),
    ("little_lW", "Little: λ·W (hesaplanan)", "soket"),
    ("cost", "Enerji maliyeti (alış − satış + güç bedeli)", "TL"),
    ("revenue", "Şarj geliri", "TL"),
    ("margin", "Brüt kâr", "TL"),
    ("lost_rev", "Kaçan gelir (karşılanmayan)", "TL"),
    ("th_max", "Trafo en yüksek sıcak nokta", "°C"),
    ("to_max", "Trafo en yüksek üst yağ", "°C"),
    ("K_max", "Trafo en yüksek yük oranı K", "pu"),
    ("aging_h", "Eşdeğer yaşlanma", "saat"),
    ("aging_rel", "Göreli yaşlanma hızı (ort.)", "pu"),
    ("bess_cycles", "BESS eşdeğer çevrim", "çevrim"),
    ("mpc_ms", "MPC ort. çözüm süresi", "ms"),
    ("mpc_fail", "MPC çözülemeyen adım", "adet"),
]
KPI_LABEL = {k: f"{l} [{u}]" for k, l, u in KPI_DEFS}


def compute_kpi(scn, log, records, sock, strategy, mpc):
    p = scn.p
    dt = scn.dt
    pg = log["pgrid"]
    imp = np.maximum(pg, 0)
    served = [r for r in records if r["durum"] == "tamamlandı"]
    started = [r for r in records if not np.isnan(r["baslangic"])]
    waits = np.array([r["bekleme_dk"] for r in started]) if started else np.array([0.0])
    stays = np.array([r["kalma_dk"] for r in served]) if served else np.array([np.nan])
    extra = np.array([r["ek_dk"] for r in served]) if served else np.array([np.nan])
    n_arr = len(records)
    unfinished = sum(1 for r in records if r["durum"].startswith(("bitmedi", "kuyrukta kaldı")))
    balked = sum(1 for r in records if r["durum"].startswith(("vazgeçti", "kuyruktan")))
    e_unmet = sum(max(r["hedef"] - r["soc_son"], 0) * r["kapasite"] for r in records)
    e_pv = scn.pv.sum() * dt
    e_curt = log["curtail"].sum() * dt
    e_exp_dc = (log["pv"] - log["curtail"] - log["pv_used"]).sum() * dt
    days = len(scn.days)
    peak = float(imp.max())
    over = pg > p["p_grid_max"] + 1e-6
    occ = log["nact"].mean()
    total_h = scn.N * dt
    lam_eff = len(started) / total_h
    W_soc = np.nanmean([r["kalma_dk"] for r in started]) / 60 if started else 0
    cost = log["cost"].sum() + p["demand_charge"] * peak * days / 30.0
    revenue = log["pev"].sum() * dt * p["sell_price"]
    k = dict(
        n_arr=n_arr, served=len(served), service_pct=100 * len(served) / max(n_arr, 1), unfinished=unfinished,
        balked=balked, peak=peak, psr=np.nan, over_min=float(over.sum() * scn.dt_min),
        over_kwh=float(np.maximum(pg - p["p_grid_max"], 0).sum() * dt),
        load_factor=float(imp.mean() / peak) if peak > 0 else 0.0,
        e_grid=float(imp.sum() * dt), e_export=float(log["export"].sum() * dt), e_ev=float(log["pev"].sum() * dt),
        e_unmet=float(e_unmet), e_pv=float(e_pv), e_curt=float(e_curt),
        scr=float(100 * (e_pv - e_curt - e_exp_dc) / e_pv) if e_pv > 0 else np.nan,
        wait_mean=float(np.mean(waits)), wait_p95=float(np.percentile(waits, 95)), wait_max=float(np.max(waits)),
        stay_mean=float(np.nanmean(stays)), extra_mean=float(np.nanmean(extra)),
        sys_mean=float(np.nanmean([r["bekleme_dk"] + r["kalma_dk"] for r in served])) if served else np.nan,
        q_max=float(log["nq"].max()), q_mean=float(log["nq"].mean()), util=float(100 * occ / len(sock)),
        little_L=float(occ), little_lW=float(lam_eff * W_soc),
        cost=float(cost), revenue=float(revenue), margin=float(revenue - cost),
        lost_rev=float(e_unmet / p["eta_chg"] * p["sell_price"]),
        th_max=float(log["theta_h"].max()), to_max=float(log["theta_o"].max()), K_max=float(log["K"].max()),
        aging_h=float(log["aging"].sum() * dt), aging_rel=float(log["aging"].mean()),
        bess_cycles=float(np.abs(log["bess_p"]).sum() * dt / (2 * p["bess_kwh"])) if p["bess_kwh"] > 0 else 0.0,
        mpc_ms=float(np.mean(mpc.solve_ms)) if (mpc and mpc.solve_ms) else np.nan,
        mpc_fail=float(mpc.fails) if mpc else np.nan,
    )
    return k


def add_relative(results):
    """PSR'yi kontrolsüz stratejiye göre ekler (aynı gün örneği)."""
    if "unc" in results:
        base = results["unc"]["kpi"]["peak"]
        for s, r in results.items():
            r["kpi"]["psr"] = 100 * (base - r["kpi"]["peak"]) / base if base > 0 else np.nan
    return results


def run_all(p, seed=None, strategies=None, progress=None):
    seed = p["seed"] if seed is None else seed
    strategies = strategies or selected_strategies(p)
    scn = Scenario(p, seed)
    res = {}
    for n, s in enumerate(strategies):
        cb = (lambda f, n=n: progress((n + f) / len(strategies))) if progress else None
        res[s] = simulate(scn, s, cb)
    add_relative(res)
    return scn, res


def run_mc(p, runs, strategies=None, progress=None, cancel=None):
    strategies = strategies or selected_strategies(p)
    out = {s: {k: [] for k, _, _ in KPI_DEFS} for s in strategies}
    for r in range(runs):
        if cancel and cancel():
            break
        cb = (lambda f, r=r: progress((r + f) / runs)) if progress else None
        _, res = run_all(p, seed=p["seed"] + r, strategies=strategies, progress=cb)
        for s in strategies:
            for k, _, _ in KPI_DEFS:
                out[s][k].append(res[s]["kpi"][k])
    return {s: {k: np.array(v, float) for k, v in d.items()} for s, d in out.items()}


def cast_param(p, key, v):
    d = p[key]
    if isinstance(d, bool):
        return bool(v)
    if isinstance(d, int):
        return int(round(v))
    return float(v)


def run_sweep(p, key, values, runs, strategies=None, progress=None, cancel=None):
    strategies = strategies or selected_strategies(p)
    out = []
    for n, v in enumerate(values):
        if cancel and cancel():
            break
        p2 = dict(p)
        p2[key] = cast_param(p, key, v)
        cb = (lambda f, n=n: progress((n + f) / len(values))) if progress else None
        out.append((p2[key], run_mc(p2, runs, strategies, cb, cancel)))
    return out


def wilcoxon_p(a, b):
    try:
        from scipy.stats import wilcoxon
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 2 or np.allclose(a[m], b[m]):
            return np.nan
        return float(wilcoxon(a[m], b[m]).pvalue)
    except Exception:
        return np.nan


# ----------------------------------------------------------------------------------------------
# DC bara basamak testi (ortalama değer, ms ölçeği)
# ----------------------------------------------------------------------------------------------
def dcbus_test(p):
    C = p["dc_C_mF"] / 1000.0
    vref = p["dc_vref"]
    kp, ki = p["dc_kp"] * 1000, p["dc_ki"] * 1000       # W/V, W/(V s)
    tau = p["dc_tau_ms"] / 1000.0
    pmax = p["dc_pafe_max"] * 1000
    Tsim = p["dc_tsim"]
    h = min(1e-5, tau / 20)
    n = int(Tsim / h) + 1
    step = max(1, n // 5000)
    t = np.arange(n) * h
    Pl = np.where(t < p["dc_t_load"], p["dc_load0"], p["dc_load1"]) * 1000 / p["eta_buck"]
    Ppv = np.where(t < p["dc_t_pv"], p["dc_pv0"], p["dc_pv1"]) * 1000
    v = vref; integ = (Pl[0] - Ppv[0]) if not p["dc_ff"] else 0.0
    pafe = Pl[0] - Ppv[0]
    V = np.empty(n); PA = np.empty(n); PR = np.empty(n)
    for k in range(n):
        e = vref - v
        ff = (Pl[k] - Ppv[k]) if p["dc_ff"] else 0.0
        pr_un = kp * e + integ + ff
        pr = min(max(pr_un, -pmax), pmax)
        if pr == pr_un or (pr_un > pmax and e < 0) or (pr_un < -pmax and e > 0):
            integ += ki * e * h          # anti-windup (koşullu integral)
        pafe += h / tau * (pr - pafe)
        v += h * (pafe + Ppv[k] - Pl[k]) / (C * max(v, 50.0))
        v = max(v, 0.0)
        V[k] = v; PA[k] = pafe; PR[k] = pr
    sl = slice(None, None, step)
    inband = (V >= p["dc_vmin"]) & (V <= p["dc_vmax"])
    return dict(t=t[sl], V=V[sl], Pafe=PA[sl] / 1000, Pref=PR[sl] / 1000, Pload=Pl[sl] / 1000, Ppv=Ppv[sl] / 1000,
                vmin=float(V.min()), vmax=float(V.max()), inband=bool(inband.all()), collapsed=bool(V.min() < 0.5 * vref),
                out_ms=float((~inband).sum() * h * 1000))


def architecture(p, e_pv_used=None):
    m, inv, rect, b = p["eta_mppt"], p["eta_inv"], p["eta_rect"], p["eta_buck"]
    ac = m * inv * rect * b
    dc = m * b
    out = dict(eta_ac=ac, eta_dc=dc, gain_pct=100 * (dc - ac) / ac)
    if e_pv_used is not None:
        # PV'nin MPPT çıkışındaki enerjisi (model PV gücü MPPT dahil)
        raw = e_pv_used / m
        out.update(e_ev_dc=raw * dc, e_ev_ac=raw * ac, e_saved=raw * (dc - ac))
    return out


# ----------------------------------------------------------------------------------------------
# Gerçek veri analizleri
# ----------------------------------------------------------------------------------------------
def demand_forecast_eval(arr_t, day_dates=None, test_frac=0.3):
    """Saatlik geliş sayısı tahmini (Denk. 7 ölçütleri).
    arr_t: ilk günün 00:00'ından itibaren saat cinsinden geliş zamanları.
    day_dates: gün indeksine karşılık gelen datetime.date listesi (hafta içi/sonu ayrımı için, isteğe bağlı).
    Tahmin A: eğitim günlerinin aynı gün tipindeki saatlik ortalaması. Tahmin B (naif): bir önceki gün."""
    arr_t = np.asarray(arr_t, float)
    nd = max(1, int(math.ceil(arr_t.max() / 24 + 1e-9))) if len(arr_t) else 1
    C = np.zeros((nd, 24))
    for t in arr_t:
        C[min(int(t // 24), nd - 1), int(t % 24)] += 1
    if nd < 2:
        return dict(ok=False, msg="Tahmin değerlendirmesi için en az 2 günlük veri gerekir.", counts=C)
    n_test = int(np.clip(round(nd * test_frac), 1, nd - 1))
    n_tr = nd - n_test
    we = np.array([d.weekday() >= 5 for d in day_dates]) if day_dates is not None and len(day_dates) == nd else None
    tr = C[:n_tr]
    if we is not None and we[:n_tr].any() and (~we[:n_tr]).any():
        prof_wd, prof_we = tr[~we[:n_tr]].mean(0), tr[we[:n_tr]].mean(0)
        predA = np.array([prof_we if we[d] else prof_wd for d in range(n_tr, nd)])
        typed = True
    else:
        prof_wd = prof_we = tr.mean(0)
        predA = np.tile(prof_wd, (n_test, 1))
        typed = False
    predB = C[n_tr - 1:nd - 1]
    act = C[n_tr:]

    def metr(pred):
        e = pred - act
        rmse = float(np.sqrt(np.mean(e ** 2)))
        mean = float(act.mean())
        m = act > 0
        return dict(rmse=rmse, nrmse=100 * rmse / mean if mean > 0 else np.nan, mae=float(np.mean(np.abs(e))),
                    mape=float(100 * np.mean(np.abs(e[m]) / act[m])) if m.any() else np.nan,
                    daily_err=float(100 * np.mean(np.abs(pred.sum(1) - act.sum(1)) / np.maximum(act.sum(1), 1))))
    return dict(ok=True, counts=C, n_train=n_tr, n_test=n_test, typed=typed, prof_wd=prof_wd, prof_we=prof_we,
                predA=predA, predB=predB, actual=act, mA=metr(predA), mB=metr(predB))


def analyze_load(t_h, P, p):
    """Ölçülmüş yük (kW) zaman serisi analizi: istatistikler, yük süresi eğrisi, günlük ısı haritası, trafo ısıl yanıtı."""
    t_h = np.asarray(t_h, float)
    P = np.asarray(P, float)
    o = np.argsort(t_h)
    t_h, P = t_h[o], P[o]
    dts = np.diff(t_h)
    dt = float(np.median(dts[dts > 0])) if (dts > 0).any() else 1.0
    lim = p["p_grid_max"]
    peak = float(P.max())
    over = P > lim
    nd = max(1, int(math.ceil((t_h.max() + dt) / 24 - 1e-9)))
    H = np.full((nd, 24), np.nan)
    sums = np.zeros((nd, 24)); cnts = np.zeros((nd, 24))
    for t, v in zip(t_h, P):
        d, h = int(t // 24), int(t % 24)
        if d < nd:
            sums[d, h] += v; cnts[d, h] += 1
    m = cnts > 0
    H[m] = sums[m] / cnts[m]
    tr = Transformer(p, dt, K0=(P[0] / max(p["tr_kva"], 1)))
    hod = t_h % 24
    amb = p["tamb_mean"] + p["tamb_amp"] * np.sin(np.pi * (hod - 9) / 12)
    th = np.zeros(len(P)); to = np.zeros(len(P)); V = np.zeros(len(P))
    for i, (v, a) in enumerate(zip(P, amb)):
        to[i], th[i], V[i], _ = tr.step(abs(v), a)
    top = np.argsort(P)[::-1][:10]
    return dict(t=t_h, P=P, dt=dt, peak=peak, mean=float(P.mean()), min=float(P.min()), energy=float(P.sum() * dt),
                load_factor=float(P.mean() / peak) if peak > 0 else 0.0, over_h=float(over.sum() * dt),
                over_kwh=float(np.maximum(P - lim, 0).sum() * dt), h80=float((P > 0.8 * lim).sum() * dt),
                h90=float((P > 0.9 * lim).sum() * dt), ldc=np.sort(P)[::-1], heat=H, days=nd,
                theta_h=th, theta_o=to, aging=V, th_max=float(th.max()), aging_h=float(V.sum() * dt),
                top=[(float(t_h[i]), float(P[i])) for i in top], amb=amb)
