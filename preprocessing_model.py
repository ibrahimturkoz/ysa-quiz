# ==============================================================================
# DIŞARIDA BIRAKILAN SÜTUNLARIN GEREKÇESİ:
# Veri setinde yer alan Record_ID ve Machine_ID sütunları yalnızca kayıt ve cihaz
# takibi sağlayan kimlik belirteçleridir; makinenin fiziksel çalışma durumuna dair
# öğrenebilir bir sayısal örüntü (bilgi) taşımadıkları ve modelin ezberlemesine
# (overfitting) yol açabilecekleri için dışarıda bırakılmıştır. Is_Anomaly sütunu
# denetimsiz (unsupervised) Autoencoder eğitiminde bir girdi özelliği değil, veri
# bölme aşamasında normal kayıtları filtrelemek ve değerlendirme aşamasında gerçek
# durumu doğrulamak için kullanılan hedef/etiket sütunudur; modele girdi olarak
# verilmesi veri sızıntısına (label leakage) neden olur. Maintenance_Note ve
# Archived_Task sütunları ise yapılandırılmamış serbest metin alanları olup proje
# kapsamı dışındaki arşiv taleplerini de barındırdığından sayısal sensör tabanlı
# Autoencoder mimarisine dahil edilmemiştir.
# ==============================================================================

import os
import random
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, Input

# Sabit tohum (Faz 1 ile tutarlı tekrarlanabilirlik için)
SEED = 42

# Varsayılan veri seti yolu (sabit kodlama yerine ortam/argüman ile değiştirilebilir değişken)
DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "factory_dataset.csv"
)

# Kullanılacak 6 sayısal sensör sütunu
SENSOR_COLUMNS = [
    "Temperature",
    "Vibration",
    "Pressure",
    "Motor_RPM",
    "Current",
    "Working_Hours",
]

# Kapsam dışı bırakılan sütunlar
EXCLUDED_COLUMNS = [
    "Record_ID",
    "Machine_ID",
    "Is_Anomaly",
    "Maintenance_Note",
    "Archived_Task",
]


def set_global_seeds(seed: int = SEED) -> None:
    """Tüm rastgelelik kaynaklarını sabitler."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_preprocess_data(
    dataset_path: str = DEFAULT_DATASET_PATH,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    factory_dataset.csv dosyasını okur, sadece 6 sayısal sensör sütununu seçer,
    normal verileri %70 train / %10 val / %20 test olarak böler, 150 anomalinin
    tamamını test setine ekler ve StandardScaler'ı yalnızca train setine fit eder.

    Döndürür:
        train_X, val_X, test_X, test_y, scaler
    """
    set_global_seeds(seed)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Veri seti bulunamadı: {dataset_path}")

    df = pd.read_csv(dataset_path)

    # Normal (Is_Anomaly == 0) ve Anomali (Is_Anomaly == 1) kayıtlarını ayır
    normal_df = df[df["Is_Anomaly"] == 0].copy()
    anomaly_df = df[df["Is_Anomaly"] == 1].copy()

    # Sadece 6 sayısal sensör sütununu seç (diğer sütunlar dışarıda bırakılır)
    normal_features = normal_df[SENSOR_COLUMNS].to_numpy(dtype=np.float64)
    anomaly_features = anomaly_df[SENSOR_COLUMNS].to_numpy(dtype=np.float64)

    # Normal kayıtları böl: %70 train (1050), %30 geçici (450)
    train_raw, temp_raw = train_test_split(
        normal_features,
        test_size=0.30,
        random_state=seed,
        shuffle=True,
    )

    # Geçici %30'luk normal veriyi 1/3 val (%10 = 150) ve 2/3 test (%20 = 300) olarak böl
    val_raw, test_normal_raw = train_test_split(
        temp_raw,
        test_size=(2.0 / 3.0),
        random_state=seed,
        shuffle=True,
    )

    # 150 anomalili kaydın tamamını test setine ekle (train ve val'e anomali sızdırılmaz!)
    test_raw = np.vstack([test_normal_raw, anomaly_features])
    test_y = np.concatenate(
        [
            np.zeros(len(test_normal_raw), dtype=np.int32),
            np.ones(len(anomaly_features), dtype=np.int32),
        ]
    )

    # StandardScaler: SADECE train verisine fit() uygulanır; val ve test'e yalnızca transform() uygulanır.
    # (Not: Scaler bu fazda diske kaydedilmez, Faz 5'te kaydedilecektir.)
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_raw)
    val_X = scaler.transform(val_raw)
    test_X = scaler.transform(test_raw)

    return train_X, val_X, test_X, test_y, scaler


def build_autoencoder(input_dim: int = 6, seed: int = SEED) -> Model:
    """
    Keras Functional API ile simetrik Autoencoder mimarisini oluşturur:
      Encoder: Input(6) -> Dense(64, relu) -> Dense(32, relu) -> Dense(16, relu) -> Bottleneck Dense(3, relu)
      Decoder: Dense(16, relu) -> Dense(32, relu) -> Dense(64, relu) -> Output Dense(6, linear)
    """
    set_global_seeds(seed)

    inputs = Input(shape=(input_dim,), name="sensor_input")

    # Encoder
    x = Dense(64, activation="relu", name="encoder_dense_64")(inputs)
    x = Dense(32, activation="relu", name="encoder_dense_32")(x)
    x = Dense(16, activation="relu", name="encoder_dense_16")(x)
    bottleneck = Dense(3, activation="relu", name="bottleneck_dense_3")(x)

    # Decoder
    x = Dense(16, activation="relu", name="decoder_dense_16")(bottleneck)
    x = Dense(32, activation="relu", name="decoder_dense_32")(x)
    x = Dense(64, activation="relu", name="decoder_dense_64")(x)
    outputs = Dense(input_dim, activation="linear", name="reconstruction_output")(x)

    model = Model(inputs=inputs, outputs=outputs, name="industrial_autoencoder")
    return model


# ==============================================================================
# PARAMETRE SAYISININ ELLE HESAPLANMASI VE model.summary() KARŞILAŞTIRMASI:
# Her tam bağlantılı (Dense) katman için parametre formülü:
#   Parametre Sayısı = (Giriş_Boyutu * Çıkış_Nöron_Sayısı) + Bias_Sayısı
#
# 1. Input (sensor_input)          : 0 parametre (giriş boyutu = 6)
# 2. encoder_dense_64 (6 -> 64)    : (6 * 64)  + 64 = 384   + 64 = 448
# 3. encoder_dense_32 (64 -> 32)   : (64 * 32) + 32 = 2,048 + 32 = 2,080
# 4. encoder_dense_16 (32 -> 16)   : (32 * 16) + 16 = 512   + 16 = 528
# 5. bottleneck_dense_3 (16 -> 3)  : (16 * 3)  + 3  = 48    + 3  = 51
# 6. decoder_dense_16 (3 -> 16)    : (3 * 16)  + 16 = 48    + 16 = 64
# 7. decoder_dense_32 (16 -> 32)   : (16 * 32) + 32 = 512   + 32 = 544
# 8. decoder_dense_64 (32 -> 64)   : (32 * 64) + 64 = 2,048 + 64 = 2,112
# 9. reconstruction_output (64->6) : (64 * 6)  + 6  = 384   + 6  = 390
# ------------------------------------------------------------------------------
# Elle Hesaplanan Toplam Eğitilebilir Parametre:
#   448 + 2,080 + 528 + 51 + 64 + 544 + 2,112 + 390 = 6,217
# Eğitilemeyen (Non-trainable) Parametre: 0
# Sonuç: Elle hesaplanan 6,217 değeri, model.summary() çıktısındaki
# "Total params: 6,217" ve "Trainable params: 6,217" ile birebir eşleşmektedir.
# ==============================================================================


if __name__ == "__main__":
    train_X, val_X, test_X, test_y, scaler = load_and_preprocess_data()

    print(f"train_X.shape : {train_X.shape}")
    print(f"val_X.shape   : {val_X.shape}")
    print(f"test_X.shape  : {test_X.shape}")

    autoencoder = build_autoencoder(input_dim=train_X.shape[1], seed=SEED)
    autoencoder.summary()
