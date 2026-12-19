# Öğrenen Trafik Işıkları 🚦

**SUMO ve PPO ile dört kollu bir kavşakta trafik sinyali kontrolü**
Bitlis Eren Üniversitesi · Makine Öğrenmesi projesi

Bir trafik ışığı, anlık kuyruklara bakarak sabit süreli bir plandan daha iyi çalışabilir mi? Bu proje, Eclipse SUMO'da tek bir kavşağı simüle ediyor ve pekiştirmeli öğrenme ajanını sabit süreli ve talebe duyarlı kontrolcülerle aynı trafik akışlarında karşılaştırıyor.

[Hızlı başlangıç](#hızlı-başlangıç) · [Deney sonuçları](#deney-sonuçları) · [Teknik rehber](PROJE_REHBERI.md) · [Sunum](SLIDES.md)

![SUMO'da sabit süreli kontrol ve PPO ile kavşak simülasyonu](outputs/presentation/assets/sumo_karsilastirma.png)

[Karşılaştırma videosu](outputs/gifs/comparison.mp4) · [Sabit süreli kontrol GIF'i](outputs/gifs/baseline.gif) · [PPO GIF'i](outputs/gifs/rl_agent.gif)

## Deney sonuçları

Kuzey–güney ağırlıklı ana senaryoda her kontrolcü aynı beş bağımsız test akışında değerlendirildi. Sabit planlardaki iki sayı sırasıyla kuzey–güney ve doğu–batı yeşil sürelerini gösteriyor.

| Kontrolcü | Araç başına bekleme (sn, ort. ± SS) | P95 bekleme (sn) | Ortalama kuyruk (araç) | Toplam CO₂ (kg) | Tamamlama (%) |
|---|---:|---:|---:|---:|---:|
| Sabit 30/30 | 40,32 ± 6,64 | 184,80 | 21,60 | 261,64 | 93,26 |
| PPO, eğitim seed'i 42 | 24,55 ± 5,16 | 89,40 | 13,25 | 229,53 | 95,56 |
| Doğrulamada seçilen sabit 25/10 | 7,72 ± 1,28 | **27,80** | 3,89 | 145,31 | **97,40** |
| Talebe duyarlı kural | **7,17 ± 0,69** | 31,20 | **3,52** | **139,55** | 97,22 |

PPO, 30/30 planına göre ortalama beklemeyi yaklaşık **%39** düşürdü. Ayarlanmış sabit plan ve talebe duyarlı kural ana senaryoda PPO’dan daha kısa ortalama bekleme sağladı. Seed 42 ile eğitilen PPO’nun P95 beklemesi başlangıç politikasına göre düştü, ancak ortalama beklemesi arttı. Sonuçlar tek bir simülasyon ağı ve tanımlı trafik dağılımlarıyla sınırlı.

- Eğitim (42, 84), doğrulama (7101, 7102) ve ana test (9101–9105) için ayrı rastgelelik tohumları kullanıldı.
- Düşük ve yoğun trafik, iki eksende dengesiz talep, ani artış ve dalgalı talep ayrıca değerlendirildi.
- [Kontrolcü kıyaslaması](outputs/results/controller_benchmark.json) · [Sabit plan adayları](outputs/results/fixed_tuning.json) · [Senaryo sonuçları](outputs/results/scenario_results.json) · [Öğrenme eğrisi](outputs/graphs/learning_curve.png)

## Sistem nasıl çalışıyor?

| Bileşen | Görevi |
|---|---|
| SUMO + TraCI | Trafik akışını simüle eder, araç ve şerit ölçümlerini okur, sinyal durumunu uygular. |
| Gymnasium | Kuyruk, yoğunluk, hız ve sinyal durumunu gözlem olarak sunar. Ajan her 5 saniyede yeşili korumayı veya faz değişikliği istemeyi seçer. |
| Sinyal denetimi | Faz değişimini sarı (3 sn) ve tümü kırmızı (1 sn) üzerinden yürütür. Simülasyon ayarları yeşili 10–90 saniye ile sınırlar. |
| Stable-Baselines3 PPO | Normalize edilmiş bekleme, kuyruk ve CO₂ bileşenlerini sırasıyla 0,45, 0,35 ve 0,20 ağırlıkla cezalandıran ödülle eğitilir. |
| Streamlit | Kayıtlı SUMO karşılaştırma videosunu tarayıcıda oynatır. |

## Hızlı başlangıç

### Docker

Docker ve Compose kuruluysa depo kökünde şu komutları çalıştır:

```powershell
git clone https://github.com/nazarcabir/trafik-rl-projesi.git
cd trafik-rl-projesi
docker compose up -d --build
```

Paneli [localhost:8501](http://localhost:8501) adresinde aç. Compose, yerel `outputs/` dizinini konteynere bağlar. Depodaki kayıtlı demo ilk açılışta oynatılabilir.

### Windows ve Python

Python **3.13** ve Eclipse SUMO **1.28.0** kur. `SUMO_HOME` değişkenini SUMO kurulum köküne ayarla ve bu dizindeki `bin` klasörünü `PATH` değişkenine ekle. Aşağıdaki komutları depo kökünde çalıştır.

```powershell
sumo --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Kavşağı doğrudan SUMO-GUI’de açmak için `sumo-gui -c env/network/network.sumocfg` komutunu kullan.

## Deneyleri yeniden üretme

Aşağıdaki komutlar iki PPO eğitimini, performans karşılaştırmalarını ve görselleri üretir. Eğitim ve değerlendirme mevcut deney çıktılarını güncelleyebilir.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m training.train_rl --timesteps 20000 --n-envs 3 --seed 42
.\.venv\Scripts\python.exe -m training.train_rl --timesteps 20000 --n-envs 3 --seed 84 --run-dir outputs/runs/seed_84
.\.venv\Scripts\python.exe -m evaluation.evaluate
.\.venv\Scripts\python.exe -m evaluation.benchmark
.\.venv\Scripts\python.exe -m evaluation.generate_gif
```

`--resume` ile eğitime aynı yapılandırma ve çıktı dizinindeki son checkpoint’ten devam edebilirsin. Yalnızca ana test için `evaluation.evaluate --main-only`, yalnızca sabit plan seçimi için `evaluation.benchmark --tune-only` kullan. Talep profilleri, yeşil süreleri, ödül ağırlıkları ve eğitim ayarları [config.yaml](config.yaml) dosyasında yer alır.

## Depo yapısı

| Yol | İçerik |
|---|---|
| [env/](env/) | SUMO ağı, örnek rotalar ve Gymnasium ortamı |
| [training/](training/) | Rota üretimi, sabit süreli kontrol, ödül hesabı ve PPO eğitimi |
| [evaluation/](evaluation/) | Metrikler, kontrolcü kıyaslaması ve demo üretimi |
| [dashboard/](dashboard/) | Kayıtlı simülasyon videosunu oynatan Streamlit uygulaması |
| [tests/](tests/) | Faz geçişleri, ortam, metrikler ve değerlendirme testleri |
| [outputs/](outputs/) | Eğitilmiş modeller, deney raporları, grafikler ve demo kayıtları |

[Teknik rehber ve literatür](PROJE_REHBERI.md#literatür-taraması) · [Sunum](SLIDES.md) · [Savunma notları](DEFENSE.md)
