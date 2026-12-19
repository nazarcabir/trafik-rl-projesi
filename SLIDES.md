---
marp: true
paginate: true
size: 16:9
style: |
  section { font-family: Arial, sans-serif; background: #F4F8FD; color: #142D46; padding: 45px 62px; font-size: 25px; }
  section.cover { background: #0D2238; color: white; }
  section.cover h1 { color: white; font-size: 64px; }
  h1 { color: #122C48; font-size: 44px; }
  h2, strong { color: #0869AD; }
  section.cover h2 { color: #FFAB55; }
  table { width: 100%; font-size: 22px; }
  th { background: #164E78; color: white; }
  td, th { padding: 10px 14px; }
  small { font-size: 16px; }
---

<!-- _class: cover -->
<!-- _paginate: false -->

# Öğrenen Trafik Işıkları

## SUMO + PPO ile tek kavşak kontrolü

Bitlis Eren Üniversitesi
Bilgisayar Mühendisliği · Makine Öğrenmesi

Nazar Cabir
Öğretim üyesi İbrahim Ayaz

![bg right:38%](outputs/presentation/assets/sumo_kavsak.png)

<!-- Konuşmacı notu: Bu projede trafik ışıklarının araçlara bakarak karar vermesini denedik. Bilgisayarda tek bir kavşak kurduk. Öğrenen ışıkları sabit süreli ışıklarla karşılaştırdık. -->

---

# Problem ve Çözüm Önerisi

- **Problem** · Trafik gün içinde ve yönlere göre değişir. Sabit süreli ışıklar boş yöne yeşil verirken yoğun yönde kuyruk, bekleme, yakıt tüketimi ve CO₂ emisyonu artabilir.
- **Çözümümüz** · SUMO’da kuyruk, araç sayısı ve beklemeyi anlık gözlemleyen PPO, yeşili sürdürmeye veya faz değişikliği istemeye karar verir.
- **Hedef** · Sabit 30/30 plana göre bekleme süresini, kuyruk uzunluğunu ve tahmini CO₂ emisyonunu azaltmak.

<!-- Konuşmacı notu: Bir yön boşken diğer yönde araçların kırmızıda biriktiğini düşünün. Sabit süreli ışıklar, trafik değişse de aynı süreleri kullanıyor. Bizim sistemimiz araçlara bakıp yeşili sürdürmeye ya da diğer yöne vermeye karar veriyor. Amacımız beklemeyi, kuyruğu ve karbondioksit salımını azaltmak. -->

---

# Literatür ve yöntem seçimi

> Aynı trafik talebinde PPO, araç beklemesini ne kadar azaltabilir?

### Temel Çalışmalar

- **Varaiya (2013)** · Max-pressure, trafik talebine tepki veren sinyal kontrolüne bir örnek.
- **Wei ve ark. (2019)** · PressLight, trafik basıncını pekiştirmeli öğrenmeyle birleştirir.
- **Schulman ve ark. (2017)** · PPO, politika güncellemesini kırpılmış bir amaçla sınırlar.

### Güncel Eğilim

- 2023–2025 çalışmalarında çok ajanlı öğrenmeyle birden fazla kavşağı birlikte yönetme ve yöntemleri gerçekçi trafik simülasyonlarında kıyaslama öne çıkıyor.

Bu proje, iki faz kararı için PPO kullanır. Sabit planlar ve talebe duyarlı kural karşılaştırmaya girer.

<!-- Kaynaklar: PROJE_REHBERI.md, training/train_rl.py, evaluation/benchmark.py, https://www.sciencedirect.com/science/article/abs/pii/S0968090X24001840, https://link.springer.com/article/10.1007/s10994-023-06412-y -->

<!-- Konuşmacı notu: Bu projede doğrudan PPO yöntemini kullandık. Buradaki üç çalışma, hem PPO’nun hem de trafik ışığı kontrolünün temelini anlamamıza yardımcı oluyor. Güncel çalışmalarda ise bu yaklaşım, birden fazla kavşağın birlikte yönetildiği ve birden fazla ajanın karar verdiği sistemlere genişletiliyor. -->

---

# PPO kavşakta nasıl öğrenir?

| RL öğesi | Projedeki karşılığı |
|---|---|
| Ajan | Yeşil faza karar veren PPO politikası |
| Ortam | SUMO’daki tek kavşak, TraCI üzerinden Gymnasium’a bağlı |
| Durum / gözlem | Trafiğin ve aktif fazın 17 değerle özetlenmesi |
| Eylem | Yeşili koru veya diğer eksene geçiş iste |
| Ödül | Bekleme, kuyruk ve CO₂ maliyetlerinden hesaplanan geri bildirim |

Ajan, eylemin ardından ödülü ve yeni gözlemi alır. Öğrenme hedefi, gelecek adımların toplam getirisini artırmaktır.

<!-- Kaynaklar: env/traffic_env.py, training/reward.py, training/train_rl.py -->

<!-- Konuşmacı notu: Sistem önce kavşakta neler olduğuna bakıyor. Sonra ya yeşili açık tutuyor ya da diğer yöne geçmek istiyor. Her karardan sonra beklemeye, kuyruğa ve karbondioksit salımına göre bir puan alıyor. Denedikçe hangi kararların daha iyi sonuç verdiğini öğreniyor. -->

---

# Ödül ve Ceza Sistemi (Puanlama Tablosu)

Yeşili sürdürmek veya değiştirmek, sonraki trafik durumuna göre puanı etkiler.

| Neye bakıyoruz? | Bu kadar artarsa (−) | Bu kadar azalırsa (+) |
|---|---|---|
| Toplam bekleme | 300 araç-saniye → −0,45 puan | 300 araç-saniye → +0,45 fark |
| Kuyrukta duran araç | 25 araç → −0,35 puan | 25 araç → +0,35 fark |
| Tahmini CO₂ salım hızı | 50 g/sn → −0,20 puan | 50 g/sn → +0,20 fark |

**Artı işareti daha az ceza demek. Karar puanı −5 ile 0 arasındadır.**

<small>Örneklerde diğer ölçüler sabit. Sınır uygulanmadan önceki puan farkları gösterilmiştir.</small>

<!-- Kaynaklar: training/reward.py, config.yaml, env/traffic_env.py -->

<!-- Konuşmacı notu: Bekleme, kuyruk ve karbondioksit arttığında puan düşüyor. Tablodaki her satır, diğer iki ölçü aynı kalırsa puanda ne kadar fark olduğunu gösteriyor. Bu değerler düştüğünde sistem daha az puan kaybediyor. Alabileceği en iyi puan sıfır. -->

---

# Trafik verisini SUMO üretir

> Hazır statik veri seti veya sabit hedef etiket yok.

1. **Senaryo + seed** · Yönlere ve zaman dilimlerine göre araç gelişleri örneklenir.
2. **Rota XML’i** · Araçların geliş zamanı, tipi ve güzergâhı belirlenir.
3. **SUMO + TraCI** · Simülasyon ilerledikçe kuyruk, araç sayısı ve bekleme okunur.
4. **PPO deneyimi** · Gözlem, eylem, ödül ve sonraki gözlem eğitim sırasında oluşur.

SUMO adımı **1 sn**, nominal karar aralığı **5 sn**.

<!-- Kaynaklar: config.yaml, training/config.py, env/traffic_env.py -->

<!-- Konuşmacı notu: Hazır veri setimiz yok, veriyi simülasyon programı üretiyor. Program araçların ne zaman ve hangi yönden geleceğini belirliyor. Trafik aktıkça araç sayısını, beklemeyi ve kuyruğu ölçüyoruz. -->

---

# Değerlendirme Metrikleri

| Metrik | Ne ölçer? |
|---|---|
| **Ortalama Bekleme Süresi (sn)** | Araçların kavşakta ortalama ne kadar beklediğini ölçer. |
| **P95 Bekleme Süresi (sn)** | En uzun bekleyen %5’lik dilimin eşiğini gösterir ve uzun gecikmeleri görünür kılar. |
| **Ortalama Kuyruk Uzunluğu (araç)** | Dört yaklaşımda aynı anda bekleyen araç sayısının zaman ortalaması. |
| **Rotayı Tamamlayan Araç Sayısı** | Simülasyon süresinde kavşağı geçip rotasını bitiren toplam araç. |
| **SUMO CO₂ Tahmini (kg)** | Emisyon tabanlı çevresel maliyet tahmini. |
| **Bölüm Ödülü (Reward)** | Öğrenmeyi ve yakınsamayı izlemek için kullanılan bölüm toplamı. |

<!-- Kaynaklar: evaluation/metrics.py, training/reward.py, config.yaml -->

<!-- Konuşmacı notu: Başarıyı araçların ne kadar beklediğine ve kuyruğun ne kadar kısaldığına bakarak ölçüyoruz. En çok bekleyen araçların durumuna da ayrıca bakıyoruz. Kaç aracın yolunu bitirdiğini sayıyor ve karbondioksit salımını tahmin ediyoruz. Eğitimde ise sistemin aldığı puanı izliyoruz. -->

---

# PPO’nun küçük aktör–kritik ağı

> 17 giriş = 4 kuyruk + 4 araç sayısı + 4 bekleme + 2 faz + 3 süre bilgisi

| Kol | Gizli katmanlar | Çıkış |
|---|---|---|
| **Aktör** | 64 → 64, Tanh | İki eylem skoru. 0: koru, 1: geçiş iste. |
| **Kritik** | 64 → 64, Tanh | Tek V(s) değeri, beklenen gelecek getirisinin tahmini |

Güvenlik denetimi, geçiş isteğini yeşil süre sınırları ve ara fazlara göre uygular.

<!-- Kaynaklar: training/train_rl.py, env/traffic_env.py, outputs/models/best_model.zip -->

<!-- Konuşmacı notu: Sistem kavşakla ilgili 17 bilgiyi birlikte değerlendiriyor. Bir yanı yeşili sürdürmek veya diğer yöne geçmek için karar veriyor. Diğer yanı önümüzdeki adımlarda ne kadar puan alınabileceğini tahmin ediyor. Işık değişirken güvenlik kuralları her zaman uygulanıyor. -->

---

# Ayrı rotalarla genelleme testi

| Aşama | Seed | Rolü |
|---|---|---|
| Eğitim | PPO 42 ve 84 | İki eğitim koşusu. Rastgele eğitim rotaları 1.000.000–1.999.999. |
| Doğrulama | 7101 ve 7102 | PPO checkpoint’i ve ayarlanmış sabit planın seçimi |
| Ana test | 9101 | Donmuş PPO ile sabit 30/30’un eşleştirilmiş testi |
| Beş rotalı test | 9101–9105 | Aynı senaryodaki görülmemiş rotalarda değerlendirme |

Test rotaları eğitim ve model seçiminin dışında tutulur. Böylece sonuçlar, tek kavşakta görülmemiş trafik akışlarına genellemeyi ölçer.

<!-- Kaynaklar: config.yaml, env/traffic_env.py, training/train_rl.py, outputs/logs/training_summary.json -->

<!-- Konuşmacı notu: Sistem aynı trafiği ezberlemesin diye son test için ayrı rotalar ayırdık. Hangi sürümün kullanılacağını seçerken bu rotalara bakmadık. Son denemelerde, aynı kavşakta daha önce görmediği araç akışlarına nasıl tepki verdiğini ölçtük. -->

---

# Doğrulama ödülü 10.002. adımda platoya girdi

![w:1080](outputs/presentation/assets/streamlit_egitim_odulu.png)

| Seed 42 eğitim koşusu · doğrulama 7101 ve 7102 | Başlangıç | 10.002. adım–20.460. adım |
|---|---:|---:|
| Bölüm ödülü | −444 | **−303** |
| Ortalama bekleme | 23,6 sn | **25,1 sn** |

Ödül yükselirken doğrulama beklemesi de arttı.

<!-- Kaynaklar: outputs/logs/validation_curve.csv, outputs/logs/training_log.csv, outputs/graphs/learning_curve.png -->

<!-- Konuşmacı notu: Eğitim puanı yaklaşık eksi 444’ten eksi 303’e çıktı ve 10.002. adımda sabitlendi. Bu sırada ortalama bekleme yaklaşık 24 saniyeden 25 saniyeye çıktı. Sonraki slaytta göreceğimiz gibi, sabit 30/30 plana göre iyi sonuç aldık. Yine de iyi ayarlanmış 25/10 planı ve trafiğe göre çalışan kural ortalama beklemede daha iyi çıktı. -->

---

# Dört kontrolcü, aynı trafik talebi

Ana asimetrik senaryo · 1.800 sn · Seed 9101–9105 · Her seed’de tüm kontrolcülere aynı rota

| Kontrolcü | Ortalama bekleme (sn) | Grafik, 0 sn’den başlayan ölçek |
|---|---:|---|
| Sabit 30/30 | 40,3 | ████████████████████ |
| Ayarlanmış sabit 25/10 | 7,7 | ████ |
| Talebe duyarlı kural | 7,2 | ████ |
| PPO (eğitim seed 42) | 24,6 | ████████████ |

PPO, 30/30 plana göre ortalama beklemeyi **%39,1** düşürdü. En düşük ortalama bekleme talebe duyarlı kuralda görüldü.

<!-- Kaynaklar: outputs/results/controller_benchmark.json, evaluation/benchmark.py -->

<!-- Konuşmacı notu: Dört yöntemi aynı beş rotada denedik. Öğrenen sistem, sabit 30/30 plana göre ortalama beklemeyi 40,3 saniyeden 24,6 saniyeye indirdi. Bu, yüzde 39,1 düşüş demek. Ama 25/10 planı 7,7 saniye, trafiğe göre çalışan kural ise 7,2 saniyeyle daha iyi çıktı. -->

---

# Eğitim sonrası P95 bekleme düştü

Seed 42 koşusu · Aynı beş test rotasında başlangıç politikası ile seçilen PPO

| Bekleme ölçütü | Başlangıç politikası | Eğitilmiş PPO |
|---|---:|---:|
| **P95 bekleme** | 122,8 sn | **89,4 sn** |
| Ortalama bekleme | 20,6 sn | 24,6 sn |

Bekleme dağılımının üst ucunda iyileşme görülürken ortalama bekleme arttı.

<!-- Kaynak: outputs/results/controller_benchmark.json, main_test_summary.initial_42 ve main_test_summary.ppo_42 -->

<!-- Konuşmacı notu: Burada sistemi eğitimden önceki ve sonraki hâliyle karşılaştırıyoruz. En çok bekleyen yüzde 5’lik gruba giriş sınırı yaklaşık 123 saniyeden 89 saniyeye indi. Buna karşılık ortalama bekleme 20,6 saniyeden 24,6 saniyeye çıktı. -->

---

# Ana testte daha kısa kuyruk, daha çok varış

Ana asimetrik senaryo · Seed 9101 · 1.800 sn · İki koşuda aynı rota ve 980 araç girişi

| Metrik | Sabit 30/30 | PPO |
|---|---:|---:|
| Ortalama bekleme | 35,9 sn | **24,5 sn** |
| Ortalama kuyruk | ≈19 araç | **≈13 araç** |
| Rotayı tamamlayan | 918 | **934** |
| SUMO CO₂ tahmini | 242,8 kg | **227,4 kg** |

**+16 araç** rotasını tamamladı.

<!-- Kaynaklar: outputs/results/comparison_results.csv, outputs/results/comparison_results.json -->

<!-- Konuşmacı notu: Ana denemede iki yönteme de aynı rotayı ve aynı araçları verdik. Öğrenen ışıklarla ortalama bekleme 35,9 saniyeden 24,5’e indi ve kuyruk yaklaşık 19 araçtan 13 araca düştü. Rotasını bitiren araç sayısı 918’den 934’e çıktı, yani 16 araç daha yolunu tamamladı. Tahmini karbondioksit salımı da azaldı. -->

---

# Ana testte kuyruk zamanla nasıl değişti?

![w:1120](outputs/presentation/assets/streamlit_kuyruk_zaman.png)

Seed 9101 · Dört yaklaşımın toplam kuyruğu · 15 sn hareketli ortalama

<!-- Kaynaklar: outputs/results/comparison_results.json, dashboard/app.py -->

<!-- Konuşmacı notu: Grafik dört yönde bekleyen araçların toplamını gösteriyor. Çizgileri daha rahat okumak için 15 saniyelik ortalamalara bakıyoruz. Böylece aynı trafik altında kuyrukların ne zaman büyüdüğünü ve ne zaman dağıldığını karşılaştırabiliyoruz. -->

---

# SUMO simülasyon videosu

![w:740](outputs/presentation/assets/sumo_karsilastirma.png)

**Ana asimetrik senaryo (asymmetric_main) · Seed 9101 · 650–830. simülasyon saniyeleri**

Sol: sabit 30/30. Sağ: PPO. [MP4 kaydını aç](outputs/gifs/comparison.mp4).

<!-- Kaynaklar: outputs/gifs/comparison.mp4, outputs/gifs/comparison.json -->

<!-- Konuşmacı notu: Videoda solda sabit 30/30 planını, sağda öğrenen ışıkları görüyoruz. İki taraf da ana denemenin 650 ile 830. saniyeleri arasını gösteriyor. Işık değiştiğinde sıranın nasıl boşaldığına dikkat edebilirsiniz. -->

---

# Sonuç

- **Ana testte** PPO, 30/30 plana göre beklemeyi ve kuyruğu azalttı. Rotayı tamamlayan araç sayısı arttı.
- **Beş eşleştirilmiş rotada** ayarlanmış sabit plan ve talebe duyarlı kural, PPO’dan daha düşük ortalama bekleme verdi.
- **Deney kapsamı** tek bir SUMO kavşağı ve sentetik trafik akışları.

<!-- Kaynaklar: outputs/results/comparison_results.json, outputs/results/controller_benchmark.json -->

<!-- Konuşmacı notu: Sabit 30/30 plana göre iyi sonuç aldık, beş rotada ortalama bekleme yüzde 39,1 düştü. Ana denemede 16 araç daha rotasını bitirdi. Eğitimden sonra en uzun bekleyen gruba giriş sınırı yaklaşık 123 saniyeden 89’a indi. Ama iyi ayarlanmış 25/10 sabit plan ve trafiğe göre çalışan kural ortalama beklemede daha iyi çıktı. -->
