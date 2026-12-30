# FAZ 5 — Sistem Doğrulama Testleri + Model Kaydetme + predict.py

## Hedef Dosyalar
- `anomaly_model.keras`
- `scaler.joblib`
- `config.json`
- `predict.py`
- `validation_tests.py`

## Bağlam
Girdi: Faz 4'te belirlenen en iyi model.

## Görev
### A) Sistem Doğrulama Testleri (`validation_tests.py`)
8 senaryoyu test et:
1. Normal çalışma değerleri
2. Aşırı sıcaklık
3. Yüksek titreşim
4. Negatif motor devri
5. Eksik sensör bilgisi
6. Sayısal alana metin girilmesi
7. Tüm sensör değerleri sıfır
8. Sensör değerleri aynı ama bakım/arşiv notu farklı iki makine → tahminlerin **aynı** çıktığını doğrula (not alanları modeli etkilemiyor).

Geçersiz girdiler (negatif devir, eksik veri, metin) için `try/except` ile anlamlı hata mesajı üreten bir `validate_input()` fonksiyonu yaz.

### B) Model Kaydetme
- En iyi modeli `anomaly_model.keras` olarak kaydet.
- Scaler'ı `scaler.joblib` (joblib.dump) olarak kaydet.
- `config.json`'a: threshold değeri, kullanılan loss fonksiyonu, feature sırası, scaler tipi gibi ayarları yaz.

### C) `predict.py`
- Kaydedilen model/scaler/config'i yükle, **eğitim yapmadan** tahmin yap.
- Kaydetme öncesi tahmin ile kaydetme sonrası tahminin `np.allclose` ile birebir eşleştiğini doğrula ve sonucu print et.

## Güvenlik Notları (bu fazda kritik)
- `config.json` içine **asla** gerçek dosya yolu, kullanıcı adı, şifre veya API key yazma — sadece model ayarları.
- `predict.py` kullanıcıdan girdi alırken (CLI/dict) tip kontrolü yap; doğrudan `eval()`/`exec()` kullanma (kod enjeksiyonu riski).
- Kaydedilen `.keras` ve `.joblib` dosyalarının boyutunu kontrol et; repoya commit etmeden önce `.gitignore`'a büyükse ekle ya da Git LFS düşün.
- Girdi doğrulamasında negatif/eksik/metin değerler programın çökmesine değil, kontrollü bir hata mesajına yol açmalı (try/except + anlamlı mesaj, stack trace kullanıcıya gösterilmemeli).

## Token Tasarrufu
- 8 test senaryosunun sonucunu tek bir özet tablo olarak paylaş (PASS/FAIL), her birinin tüm çıktısını dökme.

## Çıktı Kontrolü
- [ ] 8 senaryonun hepsi hatasız / beklenen şekilde çalıştı
- [ ] Aynı sensör + farklı not → aynı tahmin (doğrulandı)
- [ ] Kaydetme öncesi/sonrası tahmin `allclose` ile eşleşti
- [ ] `config.json`'da hassas bilgi yok
