# FAZ 2 — Ön İşleme + Autoencoder Mimarisi

## Hedef Dosya
- `preprocessing_model.py`

## Bağlam
Girdi: Faz 1'in ürettiği `factory_dataset.csv` (zaten mevcut — **yeniden üretme, sadece oku**).

## Görev
1. Sadece 6 sayısal sensör sütununu kullan:
   `Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours`
2. Dışarıda bırakılan sütunlar: `Record_ID, Machine_ID, Is_Anomaly, Maintenance_Note, Archived_Task`
   → Kodun başına bu sütunların neden dışlandığını açıklayan 1 paragraflık yorum ekle (ID'ler bilgi taşımaz, Is_Anomaly etiket/hedef değil eğitim girdisi değil, Maintenance_Note/Archived_Task metin ve kapsam dışı).
3. Normal kayıtları böl: %70 train / %10 val / %20 test.
4. 150 anomalili kaydın tamamını test setine ekle (train/val'e anomali sızdırma).
5. `StandardScaler`: sadece **train**'e `fit`, val ve test'e sadece `transform`.
6. Giriş/çıkış `shape`'lerini `print` ile göster (train_X.shape, val_X.shape, test_X.shape).
7. Autoencoder mimarisi (Keras):
   - Encoder: Input(6) → Dense(64, relu) → Dense(32, relu) → Dense(16, relu) → Bottleneck Dense(3, relu/linear)
   - Decoder: Dense(16, relu) → Dense(32, relu) → Dense(64, relu) → Output Dense(6, linear)
8. `model.summary()` çağır; parametre sayısını elle hesaplayıp yorum satırında karşılaştır.

## Güvenlik / Kod Kalitesi Notları
- Veri okurken dosya yolunu sabit kodlama yerine değişken/argüman olarak tanımla (taşınabilirlik).
- `random_state`/`seed` sabitle (ör. 42) — tekrarlanabilirlik ve sonraki fazlarla tutarlılık için.
- Scaler nesnesini bu fazda henüz diske kaydetme (bu iş Faz 5'te yapılacak) ama fonksiyon olarak dışa aktarılabilir şekilde yaz (başka dosyadan import edilecek).
- Harici ağ bağlantısı/paket indirme gerektiren kod ekleme; sadece yerel kurulu kütüphaneleri kullan.

## Token Tasarrufu
- Sadece shape print'lerini ve `model.summary()` çıktısını paylaş; ara DataFrame'leri dökme.

## Çıktı Kontrolü
- [ ] Shape'ler mantıklı (train ~%70, val ~%10, test = %20 normal + 150 anomali)
- [ ] Scaler sadece train'e fit edildi (kod incelemesiyle doğrula)
- [ ] `model.summary()` parametre sayısı elle hesapla ile eşleşiyor
