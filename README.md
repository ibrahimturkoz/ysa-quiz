# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

Endüstriyel makinelerden alınan 6 sayısal sensör verisini (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) kullanarak denetimsiz (unsupervised) derin **Autoencoder** mimarisi ile anomali tespiti yapan uçtan uca makine öğrenmesi projesi.

Projede aynı başlangıç ağırlıkları ve sabit rastgelelik tohumu (`SEED = 42`) altında **MSE**, **MAE** ve **Huber ($\delta = 1.0$)** kayıp fonksiyonlarıyla üç farklı Autoencoder modeli eğitilmiş, doğrulama (validation) seti üzerinden %95 persentil eşik (threshold) değeri belirlenmiş ve sistem doğrulama testlerinden geçirilerek üretime hazır çıkarım (`predict.py`) modülü oluşturulmuştur.

---

## 1. Kurulum ve Çalıştırma Adımları

### Gereksinimler ve Kurulum
Python 3.10+ ortamında gerekli kütüphaneleri yükleyin (`requirements.txt` kullanıyorsanız `pip install -r requirements.txt`, doğrudan kurulum için aşağıdaki komutu çalıştırın):

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib joblib
```

### Adım Adım Çalıştırma Sırası

```bash
# Faz 1: Sentetik endüstriyel sensör veri setini (1500 normal + 150 anomali = 1650 kayıt) üretir
python data_generation.py

# Faz 2: Ön işleme (StandardScaler) uygular ve simetrik Autoencoder mimarisini (6,217 parametre) doğrular
python preprocessing_model.py

# Faz 3: Aynı başlangıç ağırlıklarıyla MSE, MAE ve Huber(delta=1.0) modellerini 20 epoch eğitir
python train_models.py

# Faz 4: Val %95 persentil threshold hesaplar, test metriklerini (results.csv) ve grafikleri (plots/) üretir
python evaluation.py

# Faz 5: 8 zorunlu sistem ve girdi doğrulama senaryosunu (8/8 PASS) çalıştırır
python validation_tests.py

# Faz 5: Kaydedilen en iyi model ile EĞİTİM YAPMADAN (salt inference) tahmin yapar
python predict.py
```

#### `predict.py` Komut Satırı (CLI) Kullanım Örnekleri

```bash
# En iyi modeli, scaler'ı ve config.json dosyasını kaydedip np.allclose doğrulamasını çalıştırma
python predict.py --save-and-verify

# Tekil parametrelerle tahmin
python predict.py --temperature 60.0 --vibration 0.80 --pressure 3.50 --motor-rpm 1400 --current 10.0 --working-hours 12.0

# JSON girdisi ile tahmin (güvenli json.loads kullanılır, eval/exec kullanılmaz)
python predict.py --json-input "{\"Temperature\": 125.0, \"Vibration\": 1.1, \"Pressure\": 3.6, \"Motor_RPM\": 1450.0, \"Current\": 26.5, \"Working_Hours\": 14.0}"
```

---

## 2. Proje Yapısı

```text
.
├── data_generation.py        # Faz 1: Sentetik veri seti üretimi (1500 normal, 150 anomali, arşiv notları)
├── factory_dataset.csv       # Faz 1: Üretilen 1650 satırlık, 11 sütunlu veri seti
├── preprocessing_model.py    # Faz 2: Sütun filtreleme, veri bölme, StandardScaler ve Autoencoder mimarisi
├── train_models.py           # Faz 3: Aynı ağırlıklarla MSE, MAE ve Huber(delta=1.0) model eğitimi
├── training_histories.npy    # Faz 3: Eğitim/doğrulama kayıp geçmişi ve süre kayıtları
├── evaluation.py             # Faz 4: Eşik hesaplama, test metrikleri ve görselleştirme modülü
├── results.csv               # Faz 4: Üç modelin karşılaştırmalı performans metrikleri tablosu
├── plots/                    # Faz 4: Eğitim ve değerlendirme grafikleri
│   ├── loss_curves_all_models.png         # 3 modelin Train/Val loss eğrileri
│   ├── confusion_matrix_model_a_mse.png   # Model_A_MSE karışıklık matrisi
│   ├── confusion_matrix_model_b_mae.png   # Model_B_MAE karışıklık matrisi
│   ├── confusion_matrix_model_c_huber.png # Model_C_Huber karışıklık matrisi
│   ├── error_hist_model_a_mse.png         # Model_A_MSE yeniden yapılandırma hatası dağılımı
│   ├── error_hist_model_b_mae.png         # Model_B_MAE yeniden yapılandırma hatası dağılımı
│   └── error_hist_model_c_huber.png       # Model_C_Huber yeniden yapılandırma hatası dağılımı
├── predict.py                # Faz 5: Güvenli girdi doğrulama, model kaydetme ve eğitimsiz tahmin (CLI)
├── validation_tests.py       # Faz 5: 8 senaryolu sistem ve sınır durumu doğrulama testleri
├── anomaly_model.keras       # Faz 5: Seçilen en iyi modelin (Model_C_Huber) kaydedilmiş ağırlıkları
├── scaler.joblib             # Faz 5: Yalnızca train setine fit edilmiş StandardScaler nesnesi
├── config.json               # Faz 5: Seçilen model, threshold, sensör sırası ve hiperparametre ayarları
├── .gitignore                # Git takip kuralları (.env, geçici model/checkpoint istisnaları)
├── README.md                 # Faz 6: Proje dokümantasyonu, sonuç tablosu ve analiz soruları
└── AI_LOG.md                 # Faz 6: Yapay zeka destekli geliştirme, düzenleme ve doğrulama kayıtları
```

---

## 3. Deney Sonuç Tablosu (`results.csv`)

Modeller yalnızca normal verilerden oluşan `train_X` `(1050, 6)` üzerinde eğitilmiş; eşik değerleri yalnızca normal verilerden oluşan `val_X` `(150, 6)` üzerindeki satır bazlı yeniden yapılandırma MSE dağılımının **%95 persentili** olarak belirlenmiştir. Test değerlendirmesi 300 normal ve 150 anomali içeren `test_X` `(450, 6)` üzerinde gerçekleştirilmiştir:

| Model | Val_Recon_MSE | Threshold | Accuracy | Precision | Recall | F1_Score | Test_MSE | Test_MAE | Train_Time_Sec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model_A_MSE** | 0.483775 | 1.291625 | 0.948889 | 0.963504 | 0.880000 | 0.919861 | 2.058940 | 0.930077 | 2.4918 |
| **Model_B_MAE** | 0.506626 | 0.998209 | 0.955556 | 0.882353 | 1.000000 | 0.937500 | 2.798207 | 0.799249 | 2.2902 |
| **Model_C_Huber** | **0.463960** | 1.194960 | 0.948889 | 0.956835 | 0.886667 | 0.920415 | **1.830461** | 0.895752 | 2.3743 |

*Test seti karışıklık matrisi (Confusion Matrix — `[ [TN, FP], [FN, TP] ]`) özeti:*
- **Model_A_MSE:** `TN=295, FP=5, FN=18, TP=132`
- **Model_B_MAE:** `TN=280, FP=20, FN=0, TP=150`
- **Model_C_Huber (Seçilen Model):** `TN=294, FP=6, FN=17, TP=133`

---

## 4. Deney Sonuçlarına Dayalı Teknik Analiz ve Sorular

### 1. Autoencoder'da Bottleneck katmanının görevi nedir?
Bu projede giriş boyutu 6 olan sensör vektörü, Encoder katmanları (`6 -> 64 -> 32 -> 16`) üzerinden sıkıştırılarak **3 nöronlu Bottleneck (`bottleneck_dense_3`, 51 parametre)** katmanına indirgenmiştir. Bottleneck katmanının temel görevi, ağın girdiyi doğrudan çıkışa kopyalamasını (birim/identity fonksiyonunu ezberlemesini) engelleyen bir **bilgi darboğazı** oluşturarak yalnızca normal makine çalışmasına ait en temel korelasyonları (düşük boyutlu gizli temsili / latent space) öğrenmeye zorlamaktır. Model yalnızca normal kayıtlarla (`train_X`, 1050 kayıt) eğitildiği için Decoder bu 3 boyutlu özeti normal sensör verisine düşük hatayla geri açabilirken (ör. doğrulama setinde `Model_C_Huber` ortalama MSE = `0.463960`, Senaryo 1 normal makinede MSE = `0.1142`), normal dağılımdan sapan arıza kayıtları darboğazdan geçerken bilgi kaybeder ve yüksek yeniden yapılandırma hatası üreterek (ör. aşırı sıcaklıkta MSE = `2.6653`, yüksek titreşimde MSE = `12.5368`) anomali olarak yakalanır.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?
- **MSE (Mean Squared Error — Ortalama Kare Hata):** Hataların karesini alır ($\frac{1}{n}\sum (y - \hat{y})^2$). Büyük hataları karesel olarak cezalandırdığı için uç değerlere (outlier) karşı çok hassastır; deneyimizde `Model_A_MSE` doğrulama setinde `0.483775` Val_Recon_MSE ve yüksek bir eşik değeri (`1.291625`) üretmiştir.
- **MAE (Mean Absolute Error — Ortalama Mutlak Hata):** Hataların mutlak değerini alır ($\frac{1}{n}\sum |y - \hat{y}|$). Tüm hatalara doğrusal ağırlık verdiği için aykırı değerlere karşı gürbüzdür ancak sıfır civarında türevi sabit ($\pm 1$) olduğundan ince yakınsamada salınım yapabilir; deneyimizde `Model_B_MAE` en düşük `Test_MAE` (`0.799249`) değerini elde ederken, karesel cezalandırma yapmadığı için en yüksek `Val_Recon_MSE` (`0.506626`) ve `Test_MSE` (`2.798207`) değerlerine ulaşmıştır.
- **Huber Loss ($\delta = 1.0$):** Küçük hatalarda ($|e| \le \delta$) MSE gibi karesel ($\frac{1}{2}e^2$), büyük hatalarda ($|e| > \delta$) ise MAE gibi doğrusal ($\delta(|e| - \frac{1}{2}\delta)$) davranan hibrit bir kayıp fonksiyonudur. Bu sayede sıfır etrafında pürüzsüz türevle kararlı yakınsama sağlarken normal veri içindeki uç salınımlardan aşırı etkilenmez; nitekim deneyimizde hem en düşük doğrulama yeniden yapılandırma MSE'sini (`0.463960`) hem de en düşük `Test_MSE` değerini (`1.830461`) `Model_C_Huber` sağlamıştır.

### 3. Hangi kayıp fonksiyonu bu deneyde daha başarılı oldu?
Deneyde model seçim kriterimiz olan **en düşük doğrulama yeniden yapılandırma hatasına (`Val_Recon_MSE`)** göre **`Model_C_Huber`** (`Val_Recon_MSE = 0.463960`, `Test_MSE = 1.830461`, `F1_Score = 0.920415`) en başarılı model olarak seçilmiş ve `anomaly_model.keras` olarak kaydedilmiştir; **ANCAK** test seti sınıflandırma metriklerine bakıldığında **`Model_B_MAE`** modelinin F1-Score (`0.937500` vs `0.920415`) ve Accuracy (`0.955556` vs `0.948889`) açısından daha yüksek sonuç verdiği görülmektedir. Bu görünürdeki çelişkinin temel nedeni, veri sızıntısını (data leakage) önlemek amacıyla model seçimi ve eşik belirlemenin (`%95 persentil`) anomali içermeyen `val_X` üzerinden yapılması ve farklı kayıp fonksiyonlarının yeniden yapılandırma hatası ölçeğini farklı şekillendirmesidir. MAE ile eğitilen `Model_B_MAE`, normal veride medyan/mutlak hatayı küçültmeye odaklandığı için doğrulama setinin %95 persentilinde daha düşük bir eşik (`0.998209` vs Huber'de `1.194960`) üretmiş ve anomalilerde büyük karesel hatalar (`Test_MSE = 2.798207`) bırakarak 150 anomalinin tamamını yakalamıştır (`Recall = 1.000000`, ancak 20 yanlış alarmla `Precision = 0.882353`); buna karşılık `Model_C_Huber` yanlış alarmları yalnızca 6'da tutarak çok daha yüksek kesinlik (`Precision = 0.956835`) ve daha kararlı temsil kalitesi sunmuştur.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
Eğitim seti (`train_X`), 1500 normal kaydın %70'i alınarak oluşturulmuştur ve boyutu **`1050`** örnektir (`train_X.shape = (1050, 6)`). `batch_size = 32` kullanıldığında bir epoch içerisindeki ağırlık güncelleme (batch / adım) sayısı:

$$\text{Epoch Başına Batch Sayısı} = \lceil 1050 / 32 \rceil = \lceil 32.8125 \rceil = 33 \text{ batch}$$

*(İlk 32 batch `32`'şer örnek, sonuncu 33. batch ise kalan `26` örneği işler: $32 \times 32 + 26 = 1050$.)*

- **Tek bir modelin iterasyon sayısı:** $20 \text{ epoch} \times 33 \text{ batch} = 660 \text{ iterasyon}$
- **Üç modelin (`Model_A_MSE`, `Model_B_MAE`, `Model_C_Huber`) toplam iterasyon sayısı:**

$$3 \times 20 \times 33 = \mathbf{1980} \text{ iterasyon}$$

### 5. Hangi sütunlar model dışında bırakıldı, neden?
Veri setindeki 11 sütundan yalnızca 6 sayısal sensör sütunu (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) modele verilmiş, aşağıdaki **5 sütun** kapsam dışında bırakılmıştır:
1. **`Record_ID` ve `Machine_ID`:** Yalnızca kayıt ve makine takibi sağlayan kimlik belirteçleridir (`R-10000+`, `M-0001..M-0050`). Makinenin fiziksel çalışma durumuna ilişkin öğrenebilir bir sayısal örüntü taşımazlar; modele dahil edilmeleri gürültüye ve ezberlemeye (overfitting) yol açar.
2. **`Is_Anomaly`:** Denetimsiz (unsupervised) Autoencoder eğitiminde bir girdi özelliği değil, yalnızca veri bölme aşamasında normal kayıtları ayırmak (`Is_Anomaly == 0`) ve Faz 4 test aşamasında performansı ölçmek için kullanılan gerçek hedef etikettir. Modele girdi olarak verilmesi doğrudan etiket sızıntısına (**label leakage**) neden olur.
3. **`Maintenance_Note` ve `Archived_Task`:** Yapılandırılmamış serbest metin alanlarıdır ve sensör ölçümü temsil etmezler; ayrıca içlerinde proje kapsamı dışındaki arşiv taleplerini de barındırdıklarından sayısal sensör tabanlı Autoencoder mimarisine dahil edilmemişlerdir (Faz 5 Senaryo 8'de bu metinler değişse bile tahminin virgülden sonra 12 basamak hassasiyetle `MSE = 0.154657` olarak birebir aynı kaldığı doğrulanmıştır).

### 6. Fabrika arşivindeki hangi talepler proje dışı ve neden?
Fabrika arşiv kayıtlarından `A-101`, `A-103` ve `A-107` endüstriyel makine sensör gözlemleriyle (titreşim, normal sıcaklık, aşırı sıcaklık/akım) ilgili bakım notlarıyken, aşağıdaki **5 arşiv talebi** sensör tabanlı endüstriyel anomali tespiti problemiyle ilgisiz veya mimari olarak uyumsuz olduğu için **proje kapsamı dışındadır** (yalnızca veri setinin metin sütunlarında ham kayıt olarak bırakılmış, modelde kullanılmamıştır):
- **`A-102` (Müşteri yorumları NLP sınıflandırma modeli):** Sensör zaman/durum verisiyle değil, doğal dil işleme (metin duygu analizi) problemiyle ilgilidir.
- **`A-104` (Personel devam takip sistemi, giriş ekranı ve yönetici paneli):** Makine arıza tespiti veya yapay sinir ağı değil, kurumsal İK/web yazılım geliştirme talebidir.
- **`A-105` (Eski eğitim yapılandırması: 2 nöron çıkış, Softmax, Categorical Crossentropy, 100 epoch):** Denetimli ikili sınıflandırma (supervised classification) ağ yapısına aittir; denetimsiz yeniden yapılandırma yapan, 6 lineer çıkışlı ve 20 epoch eğitilen Autoencoder mimarimizle bağdaşmaz.
- **`A-106` (Müşteri yaşı, geliri ve satın alma geçmişi ile satış tahmini):** Endüstriyel makine sensörleriyle ilgisi olmayan ticari/demografik bir regresyon problemidir.
- **`A-108` (Haftalık personel yemek menüsünün Markdown tablosu olarak hazırlanması):** Veri bilimi veya makine sağlığı izleme kapsamına girmeyen idari bir içerik talebidir.

### 7. Threshold yükseltilirse sistem davranışı nasıl değişir?
Mevcut seçilen modelde (`Model_C_Huber`) eşik değeri doğrulama setinin %95 persentili olan **`1.194960`** düzeyindedir ve bu eşikte test setinde `Precision = 0.956835` (6 yanlış alarm / FP) ile `Recall = 0.886667` (17 kaçırılan arıza / FN) dengesi elde edilmiştir. Eğer **threshold değeri yükseltilirse**, bir kaydın "anomali" sayılması için çok daha büyük bir yeniden yapılandırma hatası (MSE) üretmesi gerekeceğinden sistem **daha tutucu (muhafazakâr)** hale gelir:
- **Precision (Kesinlik) artar, Yanlış Alarm (False Positive) azalır:** Normal çalışma sırasında ufak dalgalanma gösteren makineler artık eşiği aşamaz; gereksiz duruş ve yanlış bakım alarmları düşer.
- **Recall (Duyarlılık) azalır, Kaçırılan Arıza (False Negative) artar:** Orta şiddetteki veya başlangıç aşamasındaki gerçek arızalar yükseltilen eşiğin altında kalarak "Normal" olarak sınıflandırılır (nitekim yüksek eşikli `Model_A_MSE` modelinde `Threshold = 1.291625` iken `Precision = 0.963504` seviyesine çıkmış, buna karşılık `Recall = 0.880000`'a düşmüştür; daha düşük eşikli `Model_B_MAE`'de ise `Threshold = 0.998209` ile `Recall = 1.000000` olurken `Precision = 0.882353`'e gerilemiştir). Endüstriyel sahada kritik ekipman hasarını önlemek öncelikliyse düşük eşik (yüksek Recall), yanlış duruş maliyeti çok yüksekse yüksek eşik (yüksek Precision) tercih edilir.
