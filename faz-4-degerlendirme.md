# FAZ 4 — Anomali Tespiti, Metrikler ve Grafikler

## Hedef Dosyalar
- `evaluation.py`
- `results.csv`
- `plots/` klasörü (grafikler)

## Bağlam
Girdi: Faz 3'teki 3 eğitilmiş model (bellekte veya kaydedilmiş history) + Faz 2'deki test verisi.

## Görev
1. Her model için **val** seti üzerinde reconstruction error hesapla (ortak yöntem: satır bazlı MSE).
2. Threshold = `np.percentile(val_errors, 95)`
   ⚠️ **Test verisi kesinlikle threshold belirlemede kullanılmayacak** — kodda yorum satırıyla vurgula.
3. Test seti üzerinde (reconstruction error > threshold → anomali tahmini):
   - Accuracy, Precision, Recall, F1-Score
   - MSE, MAE (reconstruction bazlı)
   - Eğitim süresi (Faz 3'ten al)
   - Threshold değeri
   → Hepsini `results.csv`'e yaz (3 satır, bir model bir satır).
4. Grafikler (`plots/` klasörüne kaydet):
   - 3 modelin loss eğrileri (train/val)
   - 3 model için Confusion Matrix
   - Hata dağılım histogramları (normal vs anomali reconstruction error)
5. Val reconstruction error'a göre en iyi modeli belirle, print et.

## Güvenlik / Dosya Yönetimi Notları
- `plots/` klasörünü yoksa `os.makedirs(exist_ok=True)` ile oluştur, üzerine yazma riskine karşı dosya adlarını model adıyla etiketle (ör. `plots/confusion_matrix_mse.png`).
- `results.csv`'yi her çalıştırmada üzerine yaz (append değil) — eski/yeni sonuç karışmasın.
- Grafik dosyaları repoya gidecekse boyutlarını makul tut (yüksek DPI gereksiz, 100-150 DPI yeterli).

## Token Tasarrufu
- `results.csv`'nin tamamını (3 satır) paylaşmak yeterli; grafikleri tek tek açıklamaya gerek yok, "plots/ klasörüne kaydedildi" demek yeterli.

## Çıktı Kontrolü
- [ ] `results.csv` 3 satır, tüm metrikler dolu
- [ ] `plots/` içinde en az 3-4 görsel var
- [ ] Threshold hesaplaması val'den, test'ten değil
- [ ] En iyi model net şekilde belirtildi
