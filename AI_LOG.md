# AI_LOG — Yapay Zeka Destekli Geliştirme ve Doğrulama Günlüğü

Bu doküman, **Endüstriyel Anomali Tespit Sistemi** projesinin Faz 1 – Faz 6 geliştirme sürecinde yapay zeka asistanı tarafından üretilen kodlar üzerinde yapılan mühendislik düzenlemelerini, karşılaşılan teknik/ortamsal sorunların çözümlerini ve uygulanan doğrulama yöntemlerini kayıt altına alır.

> **Gizlilik ve Güvenlik Notu:** Bu günlükteki tüm dosya yolları `<PROJECT_ROOT>/...` şeklinde genelleştirilmiş; yerel kullanıcı adları, makine yolları ve ortam bilgileri maskelenmiştir.

---

## 1. Kayıt Şablonu

Yeni bir faz veya modül güncellendiğinde aşağıdaki standart şablon kullanılır:

```markdown
### [FAZ-X] Modül / Dosya Adı
- **AI Tarafından Üretilen İlk Yaklaşım:** ...
- **Yapılan Düzenleme / Müdahale:** ...
- **Gerekçe (Veri Sızıntısı / Güvenlik / Mimari):** ...
- **Doğrulama Kanıtı:** ...
```

---

## 2. Faz 1–6 Gerçek Düzenleme Kayıtları

### [FAZ-1] Veri Seti Üretimi ve Kapsam Dışı Arşiv Filtresi (`data_generation.py`)
- **AI Tarafından Üretilen İlk Yaklaşım:** Sentetik sensör verisiyle birlikte `A-101`..`A-108` fabrika arşiv kayıtlarının veri setine dağıtılması.
- **Yapılan Düzenleme / Müdahale:**
  - `OUT_OF_SCOPE_KEYS = ["A-102", "A-104", "A-105", "A-106", "A-108"]` listesi açıkça tanımlandı ve kapsam sınırı modül başında belgelendi.
  - Bu kayıtların yalnızca `Maintenance_Note` ve `Archived_Task` metin sütunlarında bulunması sağlandı; sayısal sensör dağılımlarını veya `Is_Anomaly` etiketini etkilemesi engellendi.
  - Anomaliler tek tip gürültü yerine fiziksel karşılığı olan 3 ayrı arıza senaryosuna (50'şer kayıt: aşırı sıcaklık+akım, aşırı titreşim, basınç+devir düşüşü) bölündü ve `np.random.default_rng(42)` ile tam tekrarlanabilirlik sağlandı.
- **Doğrulama Kanıtı:** `factory_dataset.csv` dosyasında tam `1650` satır (`1500` normal, `150` anomali) ve `11` sütun eksiksiz (`0` null) üretildi.

### [FAZ-2] Veri Sızıntısı Önleme ve Çıkış Aktivasyonu (`preprocessing_model.py`)
- **AI Tarafından Üretilen İlk Yaklaşım:** Veri bölme, ölçekleme ve Keras Functional API ile simetrik Autoencoder kurulumu.
- **Yapılan Düzenleme / Müdahale:**
  - `Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note` ve `Archived_Task` sütunları `EXCLUDED_COLUMNS` olarak ayrıldı; yalnızca 6 sensör sütunu (`SENSOR_COLUMNS`) modele alındı.
  - Normal kayıtlar `%70` train (`1050`), `%10` val (`150`), `%20` test (`300`) olarak bölündü; `150` anomalinin tamamı yalnızca `test_X` (`450, 6`) setine eklendi.
  - `StandardScaler` **yalnızca `train_raw` üzerinde `fit_transform()`** edildi; `val_raw` ve `test_raw` üzerinde sadece `transform()` çağrıldı.
  - Standartlaştırılmış sensör değerleri negatif değerler de alabildiği için gizli katmanlarda `relu`, çıkış katmanında (`reconstruction_output`) bilgi kaybını önlemek üzere **`linear`** aktivasyon zorunlu kılındı.
- **Doğrulama Kanıtı:** Katman bazlı parametre sayısı elle hesaplanarak (`448 + 2080 + 528 + 51 + 64 + 544 + 2112 + 390 = 6,217`) `model.summary()` çıktısındaki `Total params: 6,217` ile birebir doğrulandı.

### [FAZ-3] Adil Karşılaştırma İçin Birebir Başlangıç Ağırlıkları (`train_models.py`)
- **AI Tarafından Üretilen İlk Yaklaşım:** Üç farklı kayıp fonksiyonu (MSE, MAE, Huber) için üç ayrı model nesnesi oluşturup eğitmek.
- **Yapılan Düzenleme / Müdahale:**
  - Kayıp fonksiyonları arasındaki farkın rastgele başlangıç ağırlıklarından etkilenmemesi için `create_identical_models()` fonksiyonu yazıldı. Tek bir temel model oluşturulup `clone_model()` ve `set_weights(initial_weights)` ile üç modele kopyalandı; eğitim öncesinde `np.array_equal` ile ağırlıkların özdeş olduğu kontrol edildi.
  - Her modelin eğitim döngüsü öncesinde `set_all_seeds(42)` yeniden çağrılarak mini-batch karıştırma (shuffle) sırasının da üç model için aynı olması sağlandı.
  - `Model_C_Huber` için `Huber(delta=1.0)` parametresi hem kodda sabitleştirildi hem de `training_histories.npy` içine meta veri olarak kaydedildi.
- **Doğrulama Kanıtı:** 3 model × 20 epoch × 33 batch = 1980 iterasyon deterministik olarak tamamlandı (`Final_Val_Loss`: MSE=`0.483775`, MAE=`0.472214`, Huber=`0.218169`).

### [FAZ-4] Ortak Hata Ölçeği ve Eşik Hesaplama Kuralı (`evaluation.py`)
- **AI Tarafından Üretilen İlk Yaklaşım:** Her modelin kendi eğitim `val_loss` çıktısı üzerinden eşik belirleme riski.
- **Yapılan Düzenleme / Müdahale:**
  - Modeller farklı kayıp fonksiyonlarıyla eğitilmiş olsa da adil değerlendirme için yeniden yapılandırma hatası üç modelde de ortak **`compute_row_mse(y_true, y_pred)`** (satır bazlı MSE) fonksiyonu ile hesaplandı.
  - Eşik değeri (`Threshold`), test verisine kesinlikle bakılmadan yalnızca doğrulama seti üzerinden `np.percentile(val_errors, 95)` ile hesaplandı.
  - Başsız (headless) terminal ortamlarında arayüz hatası almamak için `matplotlib.use("Agg")` eklendi ve `results.csv` dosyasının her çalıştırmada temiz yazılması için `mode="w"` sabitlendi.
  - Model seçim kriteri (`Val_Recon_MSE` minimumu -> `Model_C_Huber`: `0.463960`) ile test `F1_Score` sıralaması (`Model_B_MAE`: `0.937500`) arasındaki fark terminal çıktısında açıkça raporlandı.
- **Doğrulama Kanıtı:** `results.csv` ve `plots/` altındaki 7 görsel (`loss_curves_all_models.png`, 3× `confusion_matrix_*.png`, 3× `error_hist_*.png`) eksiksiz üretildi.

### [FAZ-5] Güvenli Girdi Doğrulama, Çıkarım ve `.gitignore` İstisnası (`predict.py`, `validation_tests.py`, `.gitignore`)
- **AI Tarafından Üretilen İlk Yaklaşım:** Kaydedilen model üzerinden CLI tahmin betiği ve doğrulama testleri.
- **Yapılan Düzenleme / Müdahale:**
  - **Güvenlik:** CLI JSON ayrıştırmasında ve girdi doğrulamada `eval()` / `exec()` kullanımı kesin olarak yasaklandı; yalnızca `json.loads()` ve tip/sınır kontrollü `validate_input()` kullanıldı.
  - Python'da `bool` sınıfı `int` alt sınıfı olduğundan (`isinstance(True, int) == True`), `True/False` girdilerinin sayısal sensör değeri olarak sızmasını engelleyen açık `isinstance(raw_val, bool)` kontrolü eklendi.
  - Fiziksel sınır kontrolleri (`Motor_RPM >= 0`, `Vibration/Pressure/Current/Working_Hours >= 0`, `Temperature >= -273.15 °C`) ve `NaN`/`Inf` filtreleri eklendi; hataların stack trace fırlatmadan `safe_validate_input()` ile yakalanması sağlandı.
  - `config.json` içerisine hiçbir yerel dosya yolu, kullanıcı adı veya gizli anahtar yazılmadı; yalnızca model meta verileri ve `threshold` (`1.1949598950276266`) kaydedildi.
  - `.gitignore` dosyasında genel model/checkpoint uzantıları (`*.keras`, `*.joblib`, `.env`) engellenirken, Faz 5 teslimatı olan hafif çıkarım dosyalarının (~129 KB ve <1 KB) repoda yer alabilmesi için `!anomaly_model.keras` ve `!scaler.joblib` istisnaları tanımlandı.

---

## 3. Karşılaşılan Hatalar / Sorunlar ve Çözümleri

1. **PowerShell Ortamında `git` Komutunun `PATH` Üzerinde Bulunamaması**
   - **Gözlenen Durum:** Otomatik doğrulama ve versiyon kontrol adımında standart PowerShell oturumunda `git` çağrıldığında `CommandNotFoundException` alındı.
   - **Çözüm:** Git istemcisinin sistem kurulum dizininde (`<PROGRAM_FILES>/Git/cmd/git.exe`) mevcut olduğu tespit edildi ve git komutları tam çalıştırılabilir yol üzerinden çağrılarak commit/push işlemleri sorunsuz yürütüldü.

2. **Model Seçim Kriteri (`Val_Recon_MSE`) ile Test `F1_Score` Farklılığı**
   - **Gözlenen Durum:** `Model_C_Huber` en düşük doğrulama hatasını (`0.463960`) ve en düşük test MSE değerini (`1.830461`) verirken, test setinde `Model_B_MAE` daha yüksek F1-Score (`0.937500` vs `0.920415`) üretti.
   - **Çözüm:** Test setine bakarak geriye dönük model değiştirmek **veri sızıntısı (test leakage)** yaratacağından seçim kriteri değiştirilmedi; `Model_C_Huber` nihai model olarak korundu ve bu durumun teknik nedeni (MAE'nin `0.998209` gibi daha düşük bir %95 persentil eşiği üreterek 20 yanlış alarma karşılık `%100` Recall yakalaması) hem `evaluation.py` çıktısında hem de `README.md` Soru 3'te şeffaf biçimde belgelendi.

3. **Çıkarım Modunda Keras Model Yükleme Uyarısı / Gereksiz Optimizer Durumu**
   - **Gözlenen Durum:** Salt tahmin (`predict.py`) aşamasında modelin eğitim derleme (compile) nesnelerine ihtiyaç duyulmaması.
   - **Çözüm:** `load_model(model_path, compile=False)` kullanılarak modelin eğitimsiz, hızlı ve bağımsız çıkarım modunda yüklenmesi sağlandı.

---

## 4. Uygulanan Doğrulama Yöntemleri

1. **Mimari Parametre Sayısı Doğrulaması (Faz 2):** Her Dense katmanı için `(giriş × çıkış) + bias` formülüyle elle hesaplanan `6,217` eğitilebilir parametre sayısı `model.summary()` ile eşleştirildi.
2. **Başlangıç Ağırlığı Özdeşlik Kontrolü (Faz 3):** Üç modelin eğitim öncesi tüm katman ağırlık tensörleri `np.array_equal` ile karşılaştırıldı; eşleşmeme durumunda `RuntimeError` fırlatacak koruma eklendi.
3. **Veri Sızıntısı (Data Leakage) Denetimi (Faz 2 & Faz 4):**
   - `StandardScaler.fit()` işleminin yalnızca `train_X` (`1050` normal kayıt) üzerinde çalıştığı doğrulandı.
   - Eşik değerinin yalnızca `val_X` (`150` normal kayıt) üzerinden `%95` persentil ile hesaplandığı, `test_X` verisinin eşik veya model seçiminde hiç kullanılmadığı doğrulandı.
4. **Kayıt Öncesi ve Sonrası `np.allclose` Birebir Eşleşme Testi (Faz 5):**
   - `anomaly_model.keras` ve `scaler.joblib` diske kaydedilmeden önceki `test_X` tahminleri ile diskten yüklendikten sonraki tahminler karşılaştırıldı:
     - `Reconstruction np.allclose`: **`True`** (`max |fark| = 0.00e+00`)
     - `Satır Bazlı MSE np.allclose`: **`True`**
     - `Scaler Transform np.allclose`: **`True`**
5. **8 Zorunlu Sistem ve Sınır Durumu Test Senaryosu (`validation_tests.py` — 8/8 PASS):**
   - **Senaryo 1 (Normal çalışma değerleri):** `NORMAL (0)` (`MSE = 0.1142 <= 1.1950`) -> **PASS**
   - **Senaryo 2 (Aşırı sıcaklık — 145 °C):** `ANOMALİ (1)` (`MSE = 2.6653 > 1.1950`) -> **PASS**
   - **Senaryo 3 (Yüksek titreşim — 5.80 mm/s):** `ANOMALİ (1)` (`MSE = 12.5368 > 1.1950`) -> **PASS**
   - **Senaryo 4 (Negatif motor devri — -250 RPM):** Çökmeden kontrollü fiziksel sınır hatası -> **PASS**
   - **Senaryo 5 (Eksik sensör — Pressure, Current yok):** Çökmeden kontrollü eksik alan hatası -> **PASS**
   - **Senaryo 6 (Sayısal alana metin — `'SEKSEN_DERECE'`):** Çökmeden kontrollü tip hatası -> **PASS**
   - **Senaryo 7 (Tüm sensör değerleri sıfır — 0.0):** `ANOMALİ (1)` (`MSE = 5.0964 > 1.1950`) -> **PASS**
   - **Senaryo 8 (Aynı sensör değerleri + farklı bakım/arşiv notu A-102/A-103 vs A-107/A-108):** İki makine için üretilen tahmin ve yeniden yapılandırma hatasının virgülden sonra `1e-12` toleransla birebir aynı olduğu (`NORMAL (0)`, `MSE1 = 0.154657 == MSE2 = 0.154657`) doğrulandı -> **PASS**
