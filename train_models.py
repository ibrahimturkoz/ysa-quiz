import os
import random
import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.losses import Huber
from tensorflow.keras.models import clone_model
from tensorflow.keras.optimizers import Adam

from preprocessing_model import (
    SEED,
    build_autoencoder,
    load_and_preprocess_data,
)

# Hiperparametreler ve sabitler
LEARNING_RATE = 0.001
EPOCHS = 20
BATCH_SIZE = 32
HUBER_DELTA = 1.0

DEFAULT_HISTORY_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "training_histories.npy"
)


def set_all_seeds(seed: int = SEED) -> None:
    """Tekrarlanabilirlik için tüm rastgelelik tohumlarını sabitler (Faz 2 ile tutarlı)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def create_identical_models(
    input_dim: int, seed: int = SEED
) -> Tuple[Model, Model, Model]:
    """
    Aynı seed ve birebir aynı başlangıç ağırlıklarına sahip 3 bağımsız Autoencoder
    modeli oluşturur (clone_model + set_weights yöntemi).
    """
    set_all_seeds(seed)
    base_model = build_autoencoder(input_dim=input_dim, seed=seed)
    initial_weights = base_model.get_weights()

    models = []
    for suffix in ("mse", "mae", "huber"):
        set_all_seeds(seed)
        cloned = clone_model(base_model)
        cloned._name = f"autoencoder_{suffix}"
        cloned.set_weights(initial_weights)
        models.append(cloned)

    # Başlangıç ağırlıklarının birebir aynı olduğunu doğrula
    for idx in (1, 2):
        for w_base, w_other in zip(models[0].get_weights(), models[idx].get_weights()):
            if not np.array_equal(w_base, w_other):
                raise RuntimeError("Başlangıç ağırlıkları modeller arasında eşleşmiyor!")

    return models[0], models[1], models[2]


def train_three_models(
    train_X: np.ndarray,
    val_X: np.ndarray,
    seed: int = SEED,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    huber_delta: float = HUBER_DELTA,
    verbose: int = 1,
    save_artifacts: bool = True,
    artifact_path: str = DEFAULT_HISTORY_PATH,
) -> Tuple[Dict[str, Model], Dict[str, Dict[str, Any]], pd.DataFrame]:
    """
    MSE, MAE ve Huber(delta=1.0) kayıp fonksiyonlarıyla 3 bağımsız Autoencoder
    modelini eğitir; süre, son loss/val_loss ve history verilerini kaydedip döndürür.
    (Not: Modeller bu fazda .keras olarak diske kaydedilmez; Faz 5'te en iyisi kaydedilecektir.)
    """
    set_all_seeds(seed)
    input_dim = train_X.shape[1]

    model_a, model_b, model_c = create_identical_models(input_dim=input_dim, seed=seed)

    print(f"[BİLGİ] Model C için Huber kayıp fonksiyonu yapılandırıldı: delta={huber_delta}")

    model_configs = [
        ("Model_A_MSE", "mse", model_a, "mse"),
        ("Model_B_MAE", "mae", model_b, "mae"),
        ("Model_C_Huber", f"Huber(delta={huber_delta})", model_c, Huber(delta=huber_delta)),
    ]

    trained_models: Dict[str, Model] = {}
    histories: Dict[str, Dict[str, Any]] = {}
    metrics_records = []

    for model_key, loss_label, model, loss_fn in model_configs:
        print(f"\n{'=' * 70}")
        print(f"Eğitim Başlıyor: {model_key} | Loss: {loss_label}")
        if "Huber" in model_key:
            print(f"Huber Parametresi -> delta = {huber_delta}")
        print(f"{'=' * 70}")

        # Her modelin veri karıştırma (batch shuffle) sırasının da adil/aynı olması için seed yenilenir
        set_all_seeds(seed)

        optimizer = Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss=loss_fn)

        start_time = time.time()
        history = model.fit(
            train_X,
            train_X,
            validation_data=(val_X, val_X),
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
        )
        elapsed_time = time.time() - start_time

        final_loss = float(history.history["loss"][-1])
        final_val_loss = float(history.history["val_loss"][-1])

        trained_models[model_key] = model
        histories[model_key] = {
            "loss": [float(v) for v in history.history["loss"]],
            "val_loss": [float(v) for v in history.history["val_loss"]],
        }

        metrics_records.append(
            {
                "Model": model_key,
                "Loss_Function": loss_label,
                "Train_Time_Sec": round(elapsed_time, 4),
                "Final_Loss": round(final_loss, 6),
                "Final_Val_Loss": round(final_val_loss, 6),
            }
        )

    summary_df = pd.DataFrame(metrics_records)

    if save_artifacts:
        artifact_payload = {
            "seed": seed,
            "hyperparameters": {
                "optimizer": "Adam",
                "learning_rate": learning_rate,
                "epochs": epochs,
                "batch_size": batch_size,
                "huber_delta": huber_delta,
            },
            "histories": histories,
            "metrics_summary": metrics_records,
        }
        np.save(artifact_path, artifact_payload, allow_pickle=True)
        print(f"\n[KAYIT] Loss history ve özet metrikler kaydedildi: {os.path.basename(artifact_path)}")

    return trained_models, histories, summary_df


if __name__ == "__main__":
    set_all_seeds(SEED)

    train_X, val_X, test_X, test_y, scaler = load_and_preprocess_data(seed=SEED)

    trained_models, histories, summary_df = train_three_models(
        train_X=train_X,
        val_X=val_X,
        seed=SEED,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        huber_delta=HUBER_DELTA,
        verbose=1,
        save_artifacts=True,
    )

    print("\n" + "=" * 70)
    print("FAZ 3 — ÜÇ MODEL EĞİTİM ÖZET TABLOSU")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)
