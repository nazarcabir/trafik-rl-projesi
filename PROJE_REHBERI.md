# Öğrenen Trafik Işıkları — Teknik ve bilimsel rehber

## Araştırma sorusu

Tek bir dört kollu, iki şeritli SUMO kavşağında PPO politikası, aynı araç talebi ve aynı güvenlik geçişleri altında beklemeyi, kuyrukları ve tahmini CO₂ salımını ne kadar değiştirebilir? Deneyde sabit 30/30 planı, doğrulamada ayarlanmış sabit plan, talebe duyarlı kontrol, eğitilmemiş politikalar ve doğrulamada seçilen politikalar karşılaştırılır. Trafik sentetik, gözlemler gürültüsüzdür. Yaya ve bisiklet fazları, acil araç önceliği, çoklu kavşak koordinasyonu ve saha kalibrasyonu kapsam dışındadır.

## Sistemin veri akışı

1. **Talep üretimi.** YAML, dört yönde araç/saat ve zaman periyotlarını tanımlar. NumPy üstel dağılımdan araçlar arası süreler örnekler. Her sabit oranlı dilim bir Poisson geliş sürecidir. Araç türü ve dönüş yönü ayrı olasılıklardan çekilir. Karışım %82 otomobil, %10 kamyonet, %8 otobüstür. Dönüşler %72 düz, %16 sağ ve %12 soldur. Bir testte bütün kontrolcüler aynı rota dosyasını kullanır.
2. **Simülasyon.** SUMO araçların hızını, araç takibini, şerit davranışını, kavşak girişini ve emisyon modelini adım adım hesaplar. TraCI, Python ile simülatör arasında gözlem, faz komutu ve metrik alışverişi sağlar. Gymnasium bu akışı öğrenme ortamına dönüştürür.
3. **Gözlem.** 17 özellik vardır. Dört yön için kuyruk, araç yoğunluğu ve yaklaşım bekleme toplamları ilk 12 özelliktir. Ardından iki faz göstergesi, geçen yeşil/üst sınır oranı, minimum yeşil bayrağı ve kalan bölüm süresinin oranı gelir. Kuyruk ve yoğunluk 40'a, bekleme 600'e bölünür. Değerler 0–1 aralığına kırpılır. Araçların tam konumları ve hızları verilmediği için gözlem trafik durumunun özetidir.
4. **Eylem ve güvenlik.** 0 mevcut yeşili korur, 1 eksen değişimi ister. Denetleyici 10 sn minimum yeşil, 90 sn üst sınır, 3 sn sarı ve 1 sn tüm kırmızı uygular. Geçişler 5 sn karar penceresinin içindedir. Üst sınıra veya bölüm sonuna ulaşan pencere kısalabilir. Faz dizgesi rolleri ve SUMO çakışma matrisi başlangıçta denetlenir. Bu sınırlar simülasyon kurallarıdır.
5. **Ödül.** Bekleme, kuyruk ve emisyon fiziksel adımlarda ölçülür. Yaklaşım beklemesi/300, kuyruk/25 ve CO₂ hızı/50.000 için ağırlıklar 0,45, 0,35 ve 0,20'dir. Her eksik emisyon adımının durma vekili kendi ölçeğine bölündükten sonra toplama katılır. Karar maliyeti bileşen ortalamalarının ağırlıklı toplamıdır. Ödül, maliyetin negatifini −5 ile 0 arasında kırpar ve kısa pencerelerde geçen sürenin nominal süreye oranıyla ölçekler. Ödülün bekleme metrik girdisi yaklaşım bekleme toplamıdır. Raporlanan araç başına bekleme ayrı olarak durma sürelerinden hesaplanır.

## Algoritmalar ve hiperparametreler

- **PPO (Proximal Policy Optimization).** İki gizli katmanı 64'er birim olan MLP, aktör ve kritik işlevlerini temsil eder. Aktör, yeşili koruma veya geçiş isteme olasılığı üretir. Kritik, gelecekteki ağırlıklı getiriyi tahmin eder. PPO, yeni ve eski politikanın eylem olasılığı oranını kullanan kırpılmış amaçla aşırı büyük politika güncellemelerini sınırlamaya çalışır. Eğitimde eylem örneklenir. Değerlendirmede politika ağırlıkları sabittir ve deterministik eylem seçilir.
- **GAE (Generalized Advantage Estimation).** Ardışık zamansal fark hatalarından bir eylemin beklenene göre ne kadar iyi olduğunu kestirir. γ = 0,99 ileriki ödüllerin ağırlığını, λ = 0,95 avantaj kestiriminde geçmiş farkların ağırlığını belirler.
- **Optimizasyon.** Öğrenme hızı 0,0003, kırpma 0,2, entropi katsayısı 0,015, değer kaybı katsayısı 0,5, gradyan normu üst sınırı 0,5. Toplanan veride 10 optimizasyon turu ve 64 örneklik mini gruplar kullanılır. Üç paralel ortamla bu deneyin rollout uzunluğu 1.023 toplam adımdır. Son mini grup 63 örnek içerir. 20.000 nominal hedef, son rollout tamamlandığında 20.460 adıma ulaşmıştır.
- **Sabit zamanlı kontrol.** SUMO statik faz programını döngü halinde işletir. Ayarlanmış sabit plan, sekiz önceden belirlenmiş adaydan doğrulama beklemesine göre seçilir ve testte sabit tutulur.
- **Talebe duyarlı kontrol.** Karşı eksenin normalize kuyruk ve yoğunluk puanı aktif ekseninkini belirli bir farkla aştığında değişim ister. Güvenlik denetleyicisini PPO ile paylaşır. Kural giriş sensörü özeti kullanır. Araç yönlendirme oranı ve çıkış kuyruklarını kullanan ağ düzeyinde max-pressure ayrı bir yöntemdir.

### PPO ve GAE formülleri

Aktör için oran ρₜ = π_yeni(aₜ|sₜ) / π_eski(aₜ|sₜ). Kırpılmış politika katkısı, ρₜÂₜ ile clip(ρₜ, 1 − ε, 1 + ε)Âₜ değerlerinin küçüğüdür. Kritik, tahmin ettiği V(sₜ) değerini hedeften sapmasına göre günceller. GAE, δₜ = rₜ + γV(sₜ₊₁) − V(sₜ) zamansal farkını kullanır ve ileri doğru δ terimlerini (γλ) kuvvetleriyle toplar. Son durumlarda gelecekteki değer dikkate alınmaz. Entropi terimi eğitim sırasında keşfi destekler.

## Veri sızıntısı nasıl önlendi?

| Aşama | Talep ve seed | Yapılan işlem |
|---|---|---|
| Eğitim | PPO seed'leri 42 ve 84. Bölüm rota/SUMO seed'leri 1.000.000–1.999.999 | Politika ağırlıklarını öğrenme |
| Doğrulama | Ana senaryo, seed 7101 ve 7102 | Başlangıç ve checkpoint'leri ödüle göre sıralama. Sabit planı beklemeye göre seçme |
| Ana test | Ana senaryo, seed 9101–9105 | Donmuş politikaları eşleştirilmiş trafik taleplerinde ölçme |
| Ek test | Düşük, yoğun, Kuzey-Güney yoğun, Doğu-Batı yoğun, ani artış ve dalgalı talep (seed 9101) | Trafik rejimi bazında ölçme |

Ayrık seed'ler aynı araç listesinin model seçiminden teste taşınmasını önler. Ana senaryonun dağılımı doğrulama ve ana testte aynıdır. Bazı ek trafik rejimleri, eğitimdeki rastgeleleştirilmiş rejimlere benzer. Dolayısıyla sonuçlar bağımsız trafik akışlarına aittir. Şehir, kavşak geometrisi veya sensör türü genellemesi için farklı veri ve sahalar gerekir. Test sonucuna bakarak yeni ayar seçilirse sonraki nihai test için yeni akışlar ayrılmalıdır. [Test verisi sızıntısı](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)

## Değerlendirme ve başarı metrikleri

| Metrik | Hesap ve yorum |
|---|---|
| Ortalama bekleme | Giren araç başına hızın 0,1 m/s altında ölçüldüğü toplam süre. Giriş kuyruğunu ve ufuk sonrasını kapsamaz |
| P95 bekleme | Gözlenen araç beklemelerinin 95. yüzdeliği. Uzun bekleyen taşıtları görünür kılar |
| Ortalama ve en yüksek kuyruk | Dört yaklaşımda duran araç toplamının zaman ortalaması ve tepe değeri. Yaklaşım bazında ortalama da kaydedilir |
| HBEFA3 CO₂ | Aktif araç emisyon hızları (mg/s) × adım süresi. mg toplamı 1.000'e bölünerek grama çevrilir. Simülatör tahminidir |
| Ölçüm kapsamı ve durma vekili | Geçerli ölçüm adımı oranı. Kapsam eksikse kısmi CO₂ ayrı saklanır. Durma süresi araç·s biriminde verilir |
| Seyahat süresi | Girişten varışa geçen süre, yalnızca tamamlayan araçlarda. Kontrolcüler farklı araç alt kümelerini tamamlayabilir |
| Giriş gecikmesi | Gerçek giriş ile rota dosyasındaki planlanan giriş arasındaki, adım çözünürlüğünde ölçülen süre |
| Araç bilançosu | Planlanan, giren, giriş bekleyen, girdikten sonra bitiremeyen ve bitiren araçlar. Tamamlama oranı = bitiren / planlanan |
| Çarpışma göstergesi | SUMO'nun adım bazlı çarpışmaya karışan araç sayılarının toplamı. Sıfır değeri gözlenen koşulara aittir |
| İyileşme yüzdesi | Düşük olması istenen ölçülerde 100 × (referans − PPO) / referans. Sıfır referansta oran yoktur |
| Eğitim ödülü | Bölüm boyunca karar ödüllerinin toplamı. Daha yüksek değer ağırlıklı hedefte daha iyidir |

Ortalama beklemeyi P95, kuyruk, tamamlanan araç ve CO₂ ile birlikte oku. Düşük toplam CO₂, daha az aracın giriş yapmasıyla da ortaya çıkabilir. Beş ana test seed'inin ortalaması ve örnek standart sapması trafik değişkenliğini gösterir. İki eğitim seed'i öğrenme rastlantısallığına dair ilk karşılaştırmayı sağlar. Bu örneklem büyüklüğü genelleme veya istatistiksel üstünlük için sınırlıdır.

## R² nedir?

R², regresyondaki belirleme katsayısıdır. **R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²**. 1 kusursuz tahmini, 0 hedef ortalamasını tahmin eden referansla aynı kareli hatayı, negatif değer daha büyük hatayı gösterir. Ayrı bir modelle gelecek trafik hacmi tahmin edilseydi R², MAE ve RMSE raporlanabilirdi. PPO bir kontrol eylemi seçtiği için bu projenin başarısı operasyonel trafik metrikleriyle ölçülür. PPO günlüklerindeki **explained variance** değer fonksiyonunun getiri değişkenliğini açıklamasına ilişkin bir eğitim tanısıdır. [R² tanımı](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)

## Öğrenme eğrisi

- **X ekseni** tüm paralel ortamlardaki toplam karar adımıdır. Fiziksel süre ayrıca simülasyon saatiyle ölçülür.
- **Y ekseni** bölüm toplam ödülüdür. Ham ödül ve hareketli ortalama birlikte görünür. Trafik zorluğu bölümden bölüme değiştiği için ham değer dalgalanır.
- **Sabit doğrulama serisi** her noktada aynı iki talebi kullanır. Adım sıfır başlangıç kontrolünü gösterir. En yüksek doğrulama ödülü checkpoint'i seçer. İlk ve son eğitim bölümü ortalamaları değişen trafik altında betimleyici bir eğilim verir.
- **Tanı ölçümleri.** Bekleme ve kuyruk eğrileri trafik maliyetlerini gösterir. PPO günlüklerindeki approx_kl, clip_fraction, entropy_loss, value_loss ve explained_variance, politika güncellemesini ve kritik tahminini anlamaya yardım eder. Ödül iyileşirken bir trafik metriği kötüleşebilir. İkisi birlikte raporlanır.

## Literatür taraması

Bu bölüm yöntemle doğrudan ilgili simülasyon, PPO ve trafik kontrolü çalışmalarını kapsayan odaklı bir taramadır.

1. **Álvarez López ve ark. (2018)** SUMO'nun araç düzeyindeki simülasyon çerçevesini tanıtır. Projenin araç hareketi ve kavşak modeli için temel kaynaktır. [Microscopic Traffic Simulation using SUMO](https://elib.dlr.de/127994/)
2. **Schulman ve ark. (2017)** PPO'nun politika güncelleme amaçlarını sunar. Proje Stable-Baselines3'ün kırpılmış PPO uygulamasını kullanır. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
3. **Schulman ve ark. (2016)** avantaj kestirimindeki yanlılık-varyans dengesini GAE ile inceler. [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
4. **Varaiya (2013)** ağ düzeyinde max-pressure sinyal kontrolünü inceler. RL karşılaştırmasına talebe tepki veren güçlü bir referans eklemenin neden önemli olduğunu gösterir. [Max pressure control of a network of signalized intersections](https://www.sciencedirect.com/science/article/abs/pii/S0968090X13001782)
5. **Wei ve ark. (2019)** trafik basıncı fikrini PressLight'ta RL ile birleştirir. Bu proje tek kavşaktaki daha basit bir talep kuralını karşılaştırmaya alır. [PressLight](https://doi.org/10.1145/3292500.3330949)
6. **Eclipse SUMO belgeleri** HBEFA3 araç sınıflarını ve TraCI emisyonlarının mg/s cinsinden dönüşümünü açıklar. [HBEFA3 modeli](https://eclipse.dev/sumo/docs/Models/Emissions/HBEFA3-based.html) · [TraCI birimleri](https://eclipse.dev/sumo/docs/TraCI/Vehicle_Value_Retrieval.html)

## Çıktılar

| Dosya | İçerik |
|---|---|
| [Ana JSON](outputs/results/comparison_results.json) ve [CSV](outputs/results/comparison_results.csv) | Bir ana bağımsız testte 30/30 ve seçilen PPO, zaman serileri ve dosya özetleri |
| [Beş seed](outputs/results/multi_seed_results.json) ve [Altı senaryo](outputs/results/scenario_results.json) | Seed ve senaryo bazında 30/30 ile PPO metrikleri |
| [Kontrolcü kıyaslaması](outputs/results/controller_benchmark.json) ve [Sabit plan seçimi](outputs/results/fixed_tuning.json) | Tüm kontrolcüler, iki eğitim seed'i ve sabit planın doğrulama adayları |
| [Öğrenme eğrisi](outputs/graphs/learning_curve.png) ve [Doğrulama CSV](outputs/logs/validation_curve.csv) | Eğitim ve sabit doğrulama eğrileri |
| [Eğitim özeti](outputs/logs/training_summary.json) ve [PPO tanıları](outputs/logs/ppo_diagnostics.jsonl) | Eğitim bütçesi, başlangıç/son doğrulama, PPO tanı ölçümleri |
| [İkinci eğitim](outputs/runs/seed_84/logs/training_summary.json) | Seed 84 için bağımsız eğitim ve doğrulama |
| [Video](outputs/gifs/comparison.mp4) ve [Zaman çizelgesi](outputs/gifs/comparison.json) | Sabit ve PPO simülasyonlarının senkronize kaydı, saniye başına bir simülasyon karesi |

## Sonuçlar

### Ana senaryo, beş bağımsız test seed'i

| Kontrolcü | Bekleme, sn (ort. ± SS) | P95 bekleme, sn | Kuyruk, araç | CO₂, kg | Tamamlama, % |
|---|---:|---:|---:|---:|---:|
| Sabit 30/30 | 40,32 ± 6,64 | 184,80 | 21,60 | 261,64 | 93,26 |
| Ayarlanmış sabit 25/10 | 7,72 ± 1,28 | 27,80 | 3,89 | 145,31 | 97,40 |
| Talebe duyarlı | 7,17 ± 0,69 | 31,20 | 3,52 | 139,55 | 97,22 |
| Başlangıç, eğitim seed 42 | 20,57 ± 4,79 | 122,80 | 10,97 | 169,84 | 95,28 |
| Seçilen PPO, eğitim seed 42 | 24,55 ± 5,16 | 89,40 | 13,25 | 229,53 | 95,56 |
| Başlangıç, eğitim seed 84 | 24,46 ± 1,66 | 85,00 | 12,87 | 195,25 | 96,25 |
| Seçilen PPO, eğitim seed 84 | 24,55 ± 5,16 | 89,40 | 13,25 | 229,53 | 95,56 |

PPO 30/30 planına göre bekleme, kuyruk ve CO₂ ortalamalarını düşürdü. Ayarlanmış sabit ve talebe duyarlı kontrolcüler bu üç ölçütte de PPO'nun önünde. Her iki PPO eğitiminin seçilen politikaları bu testlerde aynı sonuçları verdi. Bu, bütün olası gözlemlerde aynı eylemi vereceklerini göstermez. PPO 42'nin başlangıç politikasına göre P95 bekleme düştü, ancak ortalama bekleme, kuyruk ve CO₂ arttı.

Doğrulama ödülü seed 42'de **−444,46 → −302,60** (10.002. adım), seed 84'te **−390,77 → −302,60** (5.001. adım). En yüksek ödül her trafik metriğinde iyileşme anlamına gelmedi. Seed 42 doğrulamasında ortalama bekleme **23,58 → 25,07 sn** ve CO₂ **180,96 → 231,26 kg** oldu. Bu farkı analiz etmek için ileride sabit doğrulama üzerinde bekleme, emisyon ve tamamlanma hedeflerinin ağırlıkları karşılaştırılabilir.

### Ek senaryolar, araç başına ortalama bekleme (sn)

| Senaryo | Sabit 30/30 | Sabit 25/10 | Talebe duyarlı | PPO 42 |
|---|---:|---:|---:|---:|
| Düşük trafik | 10,89 | 6,51 | 4,95 | 4,52 |
| Yoğun trafik | 33,09 | 26,46 | 10,40 | 18,64 |
| Kuzey-Güney yoğun | 89,44 | 26,04 | 10,56 | 60,52 |
| Doğu-Batı yoğun | 54,72 | 115,07 | 8,11 | 44,12 |
| Ani artış | 34,03 | 9,76 | 10,40 | 22,50 |
| Dalgalı trafik | 25,45 | 31,22 | 6,71 | 16,12 |

Doğu-Batı yoğun testte PPO 30/30'a göre beklemeyi düşürdü, ancak CO₂ **334,48 → 343,92 kg** yükseldi. Talebe duyarlı kontrol bu senaryoda **8,11 sn** bekleme verdi. Düşük trafikte PPO **4,52 sn**, talebe duyarlı kural **4,95 sn** verdi. Seçilen 25/10 planı ana Kuzey-Güney ağırlıklı dağılıma ayarlandığı için Doğu-Batı yoğun akışta zorlandı.

### Yük ve boş talep kontrolleri

600 saniyelik, her yönde 1.400 araç/saat talebinde 933 araç planlandı. Sabit 30/30'da 719 araç girdi ve 535'i tamamladı. PPO'da 698 araç girdi ve 516'sı tamamladı. PPO'nun araç başına beklemesi 49,59 sn, sabitin 68,10 sn oldu. Tamamlayanların seyahat süresi PPO'da 130,10 sn, sabitte 115,38 sn idi. Bu koşu bekleme ile tamamlanma sayısının neden birlikte gösterildiğini açıkça ortaya koyuyor. 0 araç/saat kontrolünde giriş, kuyruk ve tahmini CO₂ sıfır, seyahat süresi ve yüzde iyileşme boş raporlandı.

## Sunumda vurgulanacak ayrım

Bu proje, aynı trafik talebinde kontrolcüler arası ölçülebilir bir SUMO karşılaştırması ve izlenebilir bir eğitim hattı sunar. Ajanın ağırlıklı amacı optimize etmesi, güçlü trafik kontrolüne göre üstünlük, CO₂'nin tüm koşullarda düşmesi veya sahaya hazır bir kontrol sistemi anlamına gelmez. Uygulanabilirlik için kalibre edilmiş gerçek talep, yaya fazları, farklı kavşak geometrileri, güvenlik doğrulamaları ve daha kapsamlı bağımsız deney gerekir.
