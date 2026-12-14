# VoltQueue

EV şarj istasyonları için simülasyon ve analiz aracı. İstasyon mimarisini, PV'yi, sabit bataryayı, trafo ısınmasını ve enerji yönetimi stratejilerini (kontrolsüz, DLM, tahmin beslemeli MPC) aynı gün örneği üzerinde karşılaştırır. Gerçek şarj oturumu, yük ve PV verisiyle de çalışır.

## Özellikler

- **Mimari:** ortak DC bara (merkezi AFE + DC/DC) ya da AC bara (cihaz başına doğrultucu); soket sayısı ve güçleri serbest.
- **Talep:** NHPP araç gelişleri; hafta içi, hafta sonu, bayram (κ·λ) ve 24 saatlik özel profil; çok günlü diziler; kuyruğu görüp vazgeçme ve beklerken ayrılma.
- **Araç modeli:** CC-CV güç kabul eğrisi, hedef SoC, araç bazında kabul gücü.
- **Stratejiler:** Kontrolsüz, DLM (eşit kısıntı), Öncelikli DLM, MPC-0 (ω1–ω3), MPC (ω1–ω4, karşılanmamış enerji Êq, durum tabanlı kurallar). QP çözücü: OSQP.
- **Diğer modeller:** PV (NOCT, sıcaklık katsayısı, bulut modeli, tahmin hatası), sabit batarya (BESS), IEC 60076-7 trafo ısıl modeli ve yaşlanma, zaman dilimli tarife ve maliyet, ms ölçeğinde DC bara basamak testi.
- **Analiz:** 40 ölçütlü özet, zaman serileri, soket Gantt şeması, araç kayıtları, Monte Carlo + eşleştirilmiş Wilcoxon testi, parametre taraması ve Pareto eğrisi.
- **Veri içe aktarma (CSV / XLSX):**
  - *Şarj oturumları:* gerçek araçlarla tüm stratejileri koşturur; saatlik talep profili çıkarır; talep tahminini değerlendirir (nRMSE, MAPE, günlük hata).
  - *Ölçülmüş yük:* tepe, sınır aşımı, yük süresi eğrisi, gün × saat ısı haritası, trafo ısınması.
  - *PV / ışınım:* sentetik PV profilinin yerine ölçüm ya da PVGIS verisi.
- **Web görüntüleyici:** sonuçlar tek tıkla tarayıcıda animasyonlu istasyon görünümüyle açılır (`src/viewer.html`, internet gerektirmez).

## Hızlı başlangıç

```bash
pip install -r requirements.txt
python src/main.py
```

Arayüzsüz doğrulama: `python src/main.py --selftest`, sonuç `src/selftest.txt` dosyasına yazılır.

## Veri formatları

Şablonlar `templates/` klasöründe. Ayraç (`;`, `,`, sekme) ve ondalık virgül otomatik algılanır. Sütun adları Türkçe ya da İngilizce olabilir (örneğin `gelis` / `arrival_time`).

| Tür | Zorunlu | İsteğe bağlı |
|---|---|---|
| Şarj oturumları | `gelis` (tarih-saat ya da saat) | `kapasite_kWh`, `soc0`, `hedef_soc`, `arac_kW`, `enerji_kWh` |
| Yük zaman serisi | `zaman`, `guc_kW` | — |
| PV zaman serisi | `zaman` ve `pv_kW` ya da `ghi` | — |

`templates/ornek_oturumlar_14gun.csv` sentetik bir örnektir (gerçek ölçüm değildir).

## Windows için exe

```bat
build_exe.bat
```

Çıktı: `dist\VoltQueue.exe` (tek dosya, kurulum gerektirmez).

## Proje yapısı

```
src/        simcore.py (model), gui.py (arayüz), datatab.py (veri sekmesi), dataio.py (içe aktarma), viewer.html
templates/  veri şablonları
tests/      pytest testleri
assets/     simge
```

## Kapsam ve sınırlar

Enerji yönetimi ortalama değer modeliyle Δt = 1–15 dk adımlarla çalışır. Anahtarlama davranışı ve bara gerilimi yalnızca DC bara testinde ms ölçeğinde incelenir. Sonuçlar karar desteği içindir; gerçek bir sahada kullanmadan önce modelin o sahanın ölçümleriyle doğrulanması gerekir.

TÜBİTAK 2209-B kapsamındaki "PV destekli ortak DC baralı EV şarj istasyonunda tahmin beslemeli enerji yönetimi" projesinin simülasyon altyapısıdır.

© 2026 Mansur Üzer
