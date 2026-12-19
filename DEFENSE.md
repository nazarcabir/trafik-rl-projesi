# Savunma notları

1. **Problem nedir?** Tek bir kavşakta yeşil sürelerinin gözlenen trafik talebine göre ayarlanmasını inceliyoruz. Karar, yeşili koruma veya güvenli geçiş isteme şeklindedir.
2. **Neden PPO?** Ayrık eylem uzayında aktör-kritik eğitimi ve politika güncellemelerini sınırlandıran kırpılmış kayıp sunar. DQN ve diğer RL algoritmaları bu deneyde karşılaştırılmadı.
3. **Ajan neyi görüyor?** Dört yönün kuyruğu, araç sayısı ve beklemesi, aktif faz, yeşilin süresi, geçiş izni ve bölümde kalan süre. Gözlem toplam 17 özelliktir.
4. **Güvenliği nasıl sağlıyorsunuz?** Denetleyici faz dizgelerinin rolünü ve kavşağın çakışma matrisini kontrol eder. 10–90 sn yeşil, 3 sn sarı ve 1 sn tüm kırmızı simülasyon kuralları uygulanır.
5. **Veri sızıntısı nasıl önlendi?** Test talepleri ayrıldı. Model ve sabit plan seçimi yalnızca 7101–7102 doğrulama seed'lerini kullanır. Nihai test 9101–9105 ve altı ek rejimden oluşur. Testte ağırlık güncellenmez.
6. **PPO öğrendi mi?** Sabit doğrulamada ödül iki koşuda da yükseldi. PPO 42'nin bekleme ve CO₂ doğrulama metrikleri aynı yönde değişmedi. Başlangıç, eğitim ve test ölçütleri ayrı incelenir.
7. **PPO en iyi mi?** Beş ana testte ortalama bekleme 30/30 için 40,32 sn, PPO için 24,55 sn, ayarlanmış 25/10 için 7,72 sn ve talebe duyarlı için 7,17 sn.
8. **R² kaç?** Bu kontrol deneyinde PPO bir sinyal eylemi seçiyor. R², trafik hacmi tahmini gibi regresyon görevlerinde kullanılır. Başarı ortalama/P95 bekleme, kuyruk, emisyon ve tamamlanmayla değerlendirilir. PPO'nun explained variance tanı değeri kritik tahminini incelemek içindir.
9. **CO₂ nasıl bulundu?** HBEFA3 araç emisyon hızı fiziksel adım süresiyle çarpılıp toplanır. Eksik okumaların vekil ölçütü araç·s cinsindedir.
10. **Kısıtlar neler?** Tek sentetik kavşak, iki eğitim seed'i, gürültüsüz algı ve sınırlı test senaryoları. Saha aktarımı için gerçek taleple kalibrasyon ve bağımsız faz/güvenlik doğrulaması gerekir.

[Formüller, literatür ve ayrıntılı sonuçlar](PROJE_REHBERI.md)
