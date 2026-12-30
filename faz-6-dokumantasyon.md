# FAZ 6 — Dokümantasyon (README.md + AI_LOG.md)

## Hedef Dosyalar
- `README.md`
- `AI_LOG.md`

## Bağlam
Girdi: Faz 1-5'teki **gerçek** sonuçlar (`results.csv`, `config.json`, terminal çıktıları). Uydurma sayı kullanma, dosyalardan oku.

## Görev
### README.md içeriği:
1. Proje kurulum adımları (ör. `pip install -r requirements.txt`, `python data_generation.py`, vb.)
2. Proje yapısı (klasör/dosya listesi kısa açıklamalı)
3. Sonuç tablosu (`results.csv`'den — 3 model, metrikler)
4. Aşağıdaki 7 soruya **gerçek deney sonuçlarına dayanan** net cevaplar:
   1. Autoencoder'da Bottleneck katmanının görevi nedir?
   2. MSE, MAE ve Huber Loss arasındaki fark nedir?
   3. Hangi kayıp fonksiyonu bu deneyde daha başarılı oldu? (results.csv'ye bak)
   4. Üç modelin toplam iterasyon sayısı kaçtır? (3 model × 20 epoch × batch sayısı → hesapla ve göster)
   5. Hangi sütunlar model dışında bırakıldı, neden? (Faz 2'deki gerekçe)
   6. Fabrika arşivindeki hangi talepler proje dışı ve neden? (A-102, A-104, A-105, A-106, A-108)
   7. Threshold yükseltilirse sistem davranışı nasıl değişir? (precision↑ / recall↓ trade-off'u açıkla)

### AI_LOG.md içeriği:
- Yapay zeka tarafından üretilen kodlarda yapılan düzenlemeler (şablon + gerçek kayıt)
- Karşılaşılan hatalar ve nasıl çözüldüğü
- Uygulanan doğrulama yöntemleri (Faz 5'teki 8 test, allclose kontrolü vb.)

## Güvenlik Notları
- README'de gerçek API key, sunucu adresi, kişisel bilgi paylaşma.
- Repoya push etmeden önce `.env`, `scaler.joblib`, büyük model dosyalarının `.gitignore`'da olup olmadığını kontrol et (gerekirse ekle).
- AI_LOG.md'de hata/log paylaşırken varsa hassas yol/bilgi (ör. kişisel kullanıcı adı içeren path) maskele.

## Token Tasarrufu
- README taslağını yazarken results.csv'nin tamamını değil, sadece ilgili sayıları tabloya özetleyerek kullan.

## Çıktı Kontrolü (Son Kontrol — Manuel)
- [ ] README'deki tablo sayıları `results.csv` ile birebir uyuşuyor
- [ ] 7 sorunun cevapları gerçek sonuçlara dayanıyor (genel/soyut değil)
- [ ] AI_LOG.md gerçek yapılan düzenlemeleri yansıtıyor
- [ ] Hassas bilgi/gitignore kontrolü yapıldı
