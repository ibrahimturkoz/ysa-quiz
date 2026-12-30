# FAZ 3 — Üç Model Eğitimi (MSE / MAE / Huber)

## Hedef Dosya
- `train_models.py`

## Bağlam
Girdi: Faz 2'deki mimari ve scaled veriler — `preprocessing_model.py`'dan **fonksiyon olarak import et**, kopyalama.

## Görev
1. Aynı seed + aynı başlangıç ağırlıkları ile 3 bağımsız model oluştur (`clone_model` + `set_weights` veya aynı seed ile yeniden init):
   - **Model A:** loss = `mse`
   - **Model B:** loss = `mae`
   - **Model C:** loss = `Huber(delta=1.0)` → delta değerini print ile açıkça yaz.
2. Ortak hiperparametreler: `Adam(lr=0.001)`, `epochs=20`, `batch_size=32`.
3. Her model için:
   - Eğitim süresi (`time.time()` farkı)
   - Son `loss` ve `val_loss`
   - → bir `dict`/`pandas.DataFrame`'de topla.
4. Her modelin loss history'sini (`history.history`) sonraki faz için `.npy`/`pickle` olarak kaydet.

## Güvenlik / Tekrarlanabilirlik Notları
- `tf.random.set_seed()`, `np.random.seed()`, `random.seed()` hepsini aynı sabit değerle ayarla (Faz 2 ile tutarlı).
- Modelleri henüz `.keras` olarak kaydetme (Faz 5'te en iyisi seçilip kaydedilecek) — bu fazda sadece history ve metrik dict'i kaydet.
- Eğitim sırasında `verbose=1` kullan ama log'ları dosyaya değil ekrana yaz; dev ortamına gereksiz büyük dosya bırakma.
- GPU/CPU seçimini otomatik bırak (kod ortam bağımsız çalışsın, sabit cihaz zorlaması yapma).

## Token Tasarrufu
- Eğitim loglarının tamamını paylaşma; sadece her modelin son epoch satırı + özet tablo (süre/loss/val_loss) yeterli.

## Çıktı Kontrolü
- [ ] 3 modelin de eğitimi hatasız tamamlandı
- [ ] Huber delta=1.0 açıkça loglandı
- [ ] Süre ve loss değerleri üç model için ayrı ayrı kayıtlı
