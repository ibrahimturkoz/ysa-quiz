# FAZ 1 — Veri Seti Oluşturma

## Hedef Dosyalar
- `factory_dataset.csv`
- `data_generation.py`

## Bağlam
Bu ilk faz. Önceki faza bağımlılık yok.

## Görev
1. 1500 normal (`Is_Anomaly=0`) + 150 anomali (`Is_Anomaly=1`) kayıt üret → toplam 1650 satır.
2. Sütunlar:
   `Record_ID, Machine_ID, Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours, Is_Anomaly, Maintenance_Note, Archived_Task`
3. Normal değer aralıkları:
   - Temperature: 35-85
   - Vibration: 0.1-1.5
   - Pressure: 2-5
   - Motor_RPM: 1000-1800
   - Current: 5-15
   - Working_Hours: 1-24
4. En az 3 arıza senaryosu kurgula:
   - Aşırı sıcaklık + yüksek akım
   - Aşırı titreşim
   - Anormal basınç/devir düşüşü
5. `Maintenance_Note` / `Archived_Task` alanlarına aşağıdaki arşiv notlarını rastgele dağıt (metin olarak, modelin kullanmayacağı sütunlar):
   - A-101: Motor titreşimi yüksekti. Mekanik bağlantıların kontrol edilmesi gerekiyor.
   - A-102: Müşteri yorumlarını olumlu/olumsuz/nötr sınıflandıran NLP modeli — **kapsam dışı**
   - A-103: Makine sıcaklığı normal. Son bakım tamamlandı.
   - A-104: Personel devam takip sistemi arayüzü — **kapsam dışı**
   - A-105: Eski eğitim yapılandırması (2 nöron, Softmax, CatCrossentropy, 100 epoch) — **kapsam dışı**
   - A-106: Satış tahmini projesi — **kapsam dışı**
   - A-107: Sıcaklık ve motor akımında olağan dışı artış.
   - A-108: Haftalık personel yemek menüsü — **kapsam dışı**
6. Script sonunda `df.head()` ve `df.info()` çıktısını yazdır.

## ⚠️ Önemli Kural (Kapsam Sınırı)
A-102, A-104, A-105, A-106, A-108 sadece **metin** olarak not alanlarında bulunacak.
Model bunları **asla** sayısal özellik olarak kullanmayacak — kodun başına bunu açıklayan bir yorum satırı ekle.

## Güvenlik / Veri Hijyeni Notları
- Üretilen veri tamamen sentetik olmalı; gerçek kişi/şirket adı, gerçek IP, gerçek seri no kullanma.
- `Record_ID` ve `Machine_ID` rastgele üretilsin (ör. `M-0001` formatında), gerçek sistemle eşleşen bir ID şeması kullanma.
- CSV dosyasını repoya commit etmeden önce içinde hassas bilgi (API key, şifre, token) olmadığından emin ol.
- Script'te harici bir API/URL çağrısı yok; tamamen local üretim (ağ bağlantısı gerektirmemeli).

## Token Tasarrufu
- Bu faz bittiğinde sadece `df.head()` çıktısını ve satır sayısını paylaş, tüm CSV içeriğini konuşmaya yapıştırma.

## Çıktı Kontrolü (Definition of Done)
- [ ] CSV oluştu, 1650 satır
- [ ] Sütun sayısı ve isimleri doğru
- [ ] 3+ arıza senaryosu veride görülebiliyor
- [ ] Kapsam dışı notlar (A-102 vb.) sadece metin alanında, ayrı sütun değil
