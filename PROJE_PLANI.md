# Endüstriyel Anomali Tespit Sistemi — Faz Faz Uygulama Planı

> Her fazı Antigravity'de AYRI bir prompt/görev olarak ver. Bir faz bitmeden diğerine geçme.
> Her fazda önceki fazın çıktı dosyalarını (ör. "factory_dataset.csv zaten var, onu kullan") referans göster, tüm gereksinimi tekrar yapıştırma — token tasarrufu için bu önemli.

---

## FAZ 1 — Veri Seti Oluşturma
**Hedef dosya:** `factory_dataset.csv` + `data_generation.py`

Görev:
- 1500 normal (`Is_Anomaly=0`) + 150 anomali (`Is_Anomaly=1`) kayıt üret (toplam 1650).
- Sütunlar: `Record_ID, Machine_ID, Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours, Is_Anomaly, Maintenance_Note, Archived_Task`.
- Normal aralıklar: Temperature 35-85, Vibration 0.1-1.5, Pressure 2-5, Motor_RPM 1000-1800, Current 5-15, Working_Hours 1-24.
- En az 3 arıza senaryosu (aşırı sıcaklık+yüksek akım, aşırı titreşim, anormal basınç/devir düşüşü).
- `Maintenance_Note`/`Archived_Task` alanlarına A-101 ... A-108 arşiv notlarını dağıt (metni ekle).
- **Not:** A-102, A-104, A-105, A-106, A-108 kapsam dışıdır — sadece metin olarak not alanlarında bulunsunlar, modelde kullanılmayacaklar (bunu kod içinde yorum satırıyla belirt).
- Script sonunda `.head()` ve `.info()` çıktısı göster.

**Çıktı kontrolü:** CSV oluştu mu, 1650 satır mı, sütun sayısı doğru mu?

---

## FAZ 2 — Ön İşleme + Autoencoder Mimarisi
**Girdi:** Faz 1'in `factory_dataset.csv` dosyası (zaten mevcut, yeniden üretme)
**Hedef dosya:** `preprocessing_model.py`

Görev:
- Sadece 6 sayısal sensör sütununu kullan (Record_ID, Machine_ID, Is_Anomaly, Maintenance_Note, Archived_Task dışarıda — neden dışarıda bırakıldığını 1 paragraf yorum olarak kodun başına yaz).
- Normal verileri %70 train / %10 val / %20 test böl; 150 anomaliyi tamamen test setine ekle.
- `StandardScaler`'ı sadece train'e `fit` et, diğerlerine `transform` uygula.
- Giriş/çıkış shape'lerini `print` ile göster.
- Autoencoder mimarisi (Keras Functional/Sequential):
  - Encoder: Input(6) → Dense(64) → Dense(32) → Dense(16) → Bottleneck Dense(3)
  - Decoder: Dense(16) → Dense(32) → Dense(64) → Output(6)
  - Aktivasyonlar: gizli katmanlar ReLU, çıkış katmanı linear (çünkü veriler standardize, negatif olabilir).
- `model.summary()` ile parametre sayısını doğrula + elle hesaplayıp yorum satırında karşılaştır.

**Çıktı kontrolü:** Shape print'leri doğru mu, summary parametre sayısı mantıklı mı?

---

## FAZ 3 — Üç Model Eğitimi (MSE / MAE / Huber)
**Girdi:** Faz 2'nin mimarisi ve scaled veriler (fonksiyon olarak yeniden kullan, import et)
**Hedef dosya:** `train_models.py`

Görev:
- Aynı seed + aynı başlangıç ağırlıkları (clone_model + set_weights) ile 3 model:
  - Model A: loss=MSE
  - Model B: loss=MAE
  - Model C: loss=Huber(delta=1.0) — delta değerini kodda ve çıktıda açıkça yaz.
- Ortak hiperparametreler: Adam, lr=0.001, epochs=20, batch_size=32.
- Her model için eğitim süresi (`time.time()`), son train_loss, val_loss kaydet → bir dict/DataFrame'de topla.
- Loss history'yi sonraki faz için `.npy` veya pickle olarak kaydet (grafik fazında kullanılacak).

**Çıktı kontrolü:** 3 modelin de eğitimi tamamlandı mı, süre/loss değerleri mantıklı mı?

---

## FAZ 4 — Anomali Tespiti, Metrikler ve Grafikler
**Girdi:** Faz 3'teki 3 eğitilmiş model + test verisi
**Hedef dosyalar:** `evaluation.py`, `results.csv`, `plots/` klasörü

Görev:
- Her model için val seti üzerinde reconstruction error (MSE bazlı, ortak yöntem) hesapla.
- Threshold = `np.percentile(val_errors, 95)` — **test verisi threshold belirlemede kullanılmayacak**, bunu yorum olarak vurgula.
- Test seti üzerinde: Accuracy, Precision, Recall, F1, MSE, MAE, eğitim süresi, threshold → `results.csv`'e kaydet.
- Confusion Matrix (3 model için) + Loss eğrileri + hata dağılım histogramları → `plots/` klasörüne kaydet.
- En iyi modeli (val reconstruction error'a göre) belirle ve yazdır.

**Çıktı kontrolü:** `results.csv` 3 satır mı, `plots/` içinde en az 3-4 grafik var mı?

---

## FAZ 5 — Sistem Doğrulama Testleri + Model Kaydetme + predict.py
**Girdi:** Faz 4'te seçilen en iyi model
**Hedef dosyalar:** `anomaly_model.keras`, `scaler.joblib`, `config.json`, `predict.py`, `validation_tests.py`

Görev:
- 8 test senaryosunu çalıştır (normal, aşırı sıcaklık, yüksek titreşim, negatif devir, eksik sensör, metin girişi, tüm sıfır, aynı sensör farklı not/arşiv → tahmin aynı mı?).
- Geçersiz girdiler için try/except ile kontrollü hata mesajı üreten bir `validate_input()` fonksiyonu yaz.
- En iyi modeli `anomaly_model.keras`, scaler'ı `scaler.joblib`, threshold+ayarları `config.json` olarak kaydet.
- `predict.py`: modeli/scaler'ı/config'i yükleyip eğitimsiz tahmin yapsın; kaydetme öncesi/sonrası tahminlerin birebir eşleştiğini `np.allclose` ile doğrula ve print et.

**Çıktı kontrolü:** 8 senaryonun hepsi hatasız çalıştı mı, kayıt-sonrası tahmin eşleşmesi doğrulandı mı?

---

## FAZ 6 — Dokümantasyon (README.md + AI_LOG.md)
**Girdi:** Faz 1-5'teki tüm gerçek sonuçlar (results.csv, config.json, terminal çıktıları)
**Hedef dosyalar:** `README.md`, `AI_LOG.md`

Görev:
- `README.md`: kurulum adımları, proje yapısı, sonuç tablosu (results.csv'den), ve 7 soruya **gerçek deney sonuçlarına dayanan** net cevaplar:
  1. Bottleneck'in görevi
  2. MSE/MAE/Huber farkı
  3. Hangisi daha başarılı (gerçek sonuca göre)
  4. Toplam iterasyon sayısı (3 model × 20 epoch × batch sayısı — hesapla)
  5. Hangi sütunlar dışarıda bırakıldı, neden
  6. Arşivdeki hangi talepler proje dışı (A-102, A-104, A-105, A-106, A-108) ve neden
  7. Threshold yükseltilirse sistem davranışı nasıl değişir (recall/precision trade-off)
- `AI_LOG.md`: yapılan düzenlemeler, karşılaşılan hatalar, uygulanan doğrulama yöntemleri için şablon + gerçek kayıt.

**Çıktı kontrolü:** README'deki sayılar results.csv ile uyuşuyor mu? (Sen son kontrolü manuel yap.)

---

## Genel Token Tasarrufu İpuçları
- Her fazda "önceki dosyaları oku/kullan" de, tüm spesifikasyonu tekrar yapıştırma.
- Antigravity'ye grafik/CSV gibi büyük çıktıları özetleterek göster ("results.csv'nin ilk 5 satırını yazdır" gibi), tüm içeriği konuşmaya bastırmasını isteme.
- Hata alırsan sadece hatayı ve ilgili kod bloğunu paylaş, tüm dosyayı değil.
