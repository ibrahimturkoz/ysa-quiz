import os
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras import Model

from preprocessing_model import SEED, load_and_preprocess_data
from train_models import (
    BATCH_SIZE,
    DEFAULT_HISTORY_PATH,
    EPOCHS,
    HUBER_DELTA,
    LEARNING_RATE,
    set_all_seeds,
    train_three_models,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS_PATH = os.path.join(BASE_DIR, "results.csv")
DEFAULT_PLOTS_DIR = os.path.join(BASE_DIR, "plots")
PLOT_DPI = 120

MODEL_ORDER = ["Model_A_MSE", "Model_B_MAE", "Model_C_Huber"]
MODEL_SUFFIX_MAP = {
    "Model_A_MSE": "model_a_mse",
    "Model_B_MAE": "model_b_mae",
    "Model_C_Huber": "model_c_huber",
}


def compute_row_mse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Ortak reconstruction error hesaplama yöntemi:
    Her örnek (satır) için (y_true - y_pred)^2 ortalamasını (satır bazlı MSE) döndürür.
    """
    return np.mean(np.square(y_true - y_pred), axis=1)


def compute_row_mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Her örnek (satır) için |y_true - y_pred| ortalamasını (satır bazlı MAE) döndürür."""
    return np.mean(np.abs(y_true - y_pred), axis=1)


def plot_loss_curves(
    histories: Dict[str, Dict[str, Any]],
    plots_dir: str = DEFAULT_PLOTS_DIR,
    dpi: int = PLOT_DPI,
) -> str:
    """3 modelin train/val loss eğrilerini yan yana tek bir görselde kaydeder."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, model_name in zip(axes, MODEL_ORDER):
        hist = histories[model_name]
        epochs_range = range(1, len(hist["loss"]) + 1)
        ax.plot(epochs_range, hist["loss"], label="Train Loss", marker="o", markersize=3, linewidth=1.8)
        ax.plot(epochs_range, hist["val_loss"], label="Val Loss", marker="s", markersize=3, linewidth=1.8)
        ax.set_title(f"{model_name} - Loss Eğrisi", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()

    plt.tight_layout()
    out_path = os.path.join(plots_dir, "loss_curves_all_models.png")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    plots_dir: str = DEFAULT_PLOTS_DIR,
    dpi: int = PLOT_DPI,
) -> str:
    """Tek bir model için Confusion Matrix grafiği çizer ve model adıyla kaydeder."""
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Normal (0)", "Anomali (1)"]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title=f"Confusion Matrix - {model_name}",
        ylabel="Gerçek Etiket",
        xlabel="Tahmin Edilen Etiket",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    suffix = MODEL_SUFFIX_MAP[model_name]
    out_path = os.path.join(plots_dir, f"confusion_matrix_{suffix}.png")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_error_distribution(
    test_errors: np.ndarray,
    test_y: np.ndarray,
    threshold: float,
    model_name: str,
    plots_dir: str = DEFAULT_PLOTS_DIR,
    dpi: int = PLOT_DPI,
) -> str:
    """Normal vs Anomali reconstruction error dağılım histogramını çizer ve kaydeder."""
    normal_errors = test_errors[test_y == 0]
    anomaly_errors = test_errors[test_y == 1]

    fig, ax = plt.subplots(figsize=(6.8, 4.5))

    max_err = float(np.max(test_errors))
    bins = np.linspace(0, max_err, 45)

    ax.hist(
        normal_errors,
        bins=bins,
        alpha=0.65,
        label=f"Normal (n={len(normal_errors)})",
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.hist(
        anomaly_errors,
        bins=bins,
        alpha=0.65,
        label=f"Anomali (n={len(anomaly_errors)})",
        color="#d62728",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.axvline(
        threshold,
        color="darkgreen",
        linestyle="--",
        linewidth=2.0,
        label=f"Val %95 Threshold = {threshold:.4f}",
    )

    ax.set_title(f"Reconstruction Error Dağılımı - {model_name}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Reconstruction Error (Satır Bazlı MSE)")
    ax.set_ylabel("Örnek Sayısı (Log Ölçek)")
    ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    suffix = MODEL_SUFFIX_MAP[model_name]
    out_path = os.path.join(plots_dir, f"error_hist_{suffix}.png")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def evaluate_models(
    save_plots: bool = True,
    save_csv: bool = True,
    results_path: str = DEFAULT_RESULTS_PATH,
    plots_dir: str = DEFAULT_PLOTS_DIR,
    history_path: str = DEFAULT_HISTORY_PATH,
    verbose_train: int = 0,
) -> Tuple[pd.DataFrame, str, Dict[str, Model], Dict[str, float]]:
    """
    3 modeli değerlendirir, val seti üzerinden %95 persentil threshold belirler,
    test seti metriklerini results.csv'ye yazar, grafikleri plots/ klasörüne kaydeder
    ve en iyi modeli belirler.
    """
    set_all_seeds(SEED)

    # Faz 2 ön işleme fonksiyonundan train, val ve test verilerini al
    train_X, val_X, test_X, test_y, _ = load_and_preprocess_data(seed=SEED)

    # Faz 3'te kaydedilmiş training_histories.npy varsa eğitim sürelerini ve loss geçmişini oradan oku
    saved_train_times: Dict[str, float] = {}
    saved_histories: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(history_path):
        artifact_data = np.load(history_path, allow_pickle=True).item()
        saved_histories = artifact_data.get("histories", {})
        for item in artifact_data.get("metrics_summary", []):
            saved_train_times[item["Model"]] = float(item["Train_Time_Sec"])

    # Faz 3'te modeller .keras olarak diske kaydedilmediği için aynı seed ile deterministik eğitimi çalıştır
    trained_models, live_histories, live_summary_df = train_three_models(
        train_X=train_X,
        val_X=val_X,
        seed=SEED,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        huber_delta=HUBER_DELTA,
        verbose=verbose_train,
        save_artifacts=not os.path.exists(history_path),
        artifact_path=history_path,
    )

    histories_to_use = saved_histories if saved_histories else live_histories
    live_times = dict(zip(live_summary_df["Model"], live_summary_df["Train_Time_Sec"]))

    if save_plots:
        os.makedirs(plots_dir, exist_ok=True)
        plot_loss_curves(histories_to_use, plots_dir=plots_dir, dpi=PLOT_DPI)

    results_rows = []
    thresholds: Dict[str, float] = {}

    for model_name in MODEL_ORDER:
        model = trained_models[model_name]

        # 1. VAL seti üzerinde ortak yöntemle (satır bazlı MSE) reconstruction error hesapla
        val_pred = model.predict(val_X, verbose=0)
        val_errors = compute_row_mse(val_X, val_pred)
        val_mse_mean = float(np.mean(val_errors))

        # ======================================================================
        # ÖNEMLİ KURAL (VERİ SIZINTISINI ÖNLEME):
        # Eşik (threshold) değeri YALNIZCA doğrulama (validation - val_X) seti
        # üzerindeki reconstruction error dağılımının %95'lik dilimiyle belirlenir.
        # Test verisi (test_X / test_y) KESİNLİKLE threshold belirlemede KULLANILMAZ!
        # ======================================================================
        threshold = float(np.percentile(val_errors, 95))
        thresholds[model_name] = threshold

        # 3. TEST seti üzerinde tahmin ve metrik hesaplamaları
        test_pred = model.predict(test_X, verbose=0)
        test_mse_errors = compute_row_mse(test_X, test_pred)
        test_mae_errors = compute_row_mae(test_X, test_pred)

        # Reconstruction error > threshold ise anomali (1), değilse normal (0)
        y_pred_labels = (test_mse_errors > threshold).astype(int)

        acc = float(accuracy_score(test_y, y_pred_labels))
        prec = float(precision_score(test_y, y_pred_labels, zero_division=0))
        rec = float(recall_score(test_y, y_pred_labels, zero_division=0))
        f1 = float(f1_score(test_y, y_pred_labels, zero_division=0))
        test_mse = float(np.mean(test_mse_errors))
        test_mae = float(np.mean(test_mae_errors))

        train_time = saved_train_times.get(model_name, float(live_times[model_name]))

        results_rows.append(
            {
                "Model": model_name,
                "Val_Recon_MSE": round(val_mse_mean, 6),
                "Threshold": round(threshold, 6),
                "Accuracy": round(acc, 6),
                "Precision": round(prec, 6),
                "Recall": round(rec, 6),
                "F1_Score": round(f1, 6),
                "Test_MSE": round(test_mse, 6),
                "Test_MAE": round(test_mae, 6),
                "Train_Time_Sec": round(train_time, 4),
            }
        )

        if save_plots:
            cm = confusion_matrix(test_y, y_pred_labels)
            plot_confusion_matrix(cm, model_name=model_name, plots_dir=plots_dir, dpi=PLOT_DPI)
            plot_error_distribution(
                test_errors=test_mse_errors,
                test_y=test_y,
                threshold=threshold,
                model_name=model_name,
                plots_dir=plots_dir,
                dpi=PLOT_DPI,
            )

    results_df = pd.DataFrame(results_rows)

    if save_csv:
        # Her çalıştırmada üzerine yaz (mode='w'), eski ve yeni sonuçlar karışmasın
        results_df.to_csv(results_path, mode="w", index=False)

    # 5. En iyi modeli Val reconstruction error'a (en düşük Val_Recon_MSE) göre belirle
    # (Tie-break durumunda en yüksek F1_Score dikkate alınır)
    best_idx_val = results_df["Val_Recon_MSE"].idxmin()
    best_model_by_val = str(results_df.loc[best_idx_val, "Model"])
    best_val_err = float(results_df.loc[best_idx_val, "Val_Recon_MSE"])
    best_val_f1 = float(results_df.loc[best_idx_val, "F1_Score"])

    best_idx_f1 = results_df["F1_Score"].idxmax()
    best_model_by_f1 = str(results_df.loc[best_idx_f1, "Model"])
    highest_f1 = float(results_df.loc[best_idx_f1, "F1_Score"])

    print("\n" + "=" * 75)
    print("FAZ 4 — ANOMALİ TESPİTİ VE DEĞERLENDİRME SONUÇLARI (results.csv)")
    print("=" * 75)
    print(results_df.to_string(index=False))
    print("=" * 75)
    print(
        f"[EN İYİ MODEL - Val Reconstruction Error Kriteri] -> {best_model_by_val} "
        f"(Val_Recon_MSE = {best_val_err:.6f}, F1_Score = {best_val_f1:.6f})"
    )
    print(
        f"[KARŞILAŞTIRMA - Test F1-Score Kriteri]           -> {best_model_by_f1} "
        f"(F1_Score = {highest_f1:.6f})"
    )
    print(f"[SONUÇ] Seçilen En İyi Model: {best_model_by_val}")
    if save_plots:
        print(f"[GRAFİKLER] Tüm grafikler '{os.path.basename(plots_dir)}/' klasörüne kaydedildi.")
    print("=" * 75)

    return results_df, best_model_by_val, trained_models, thresholds


if __name__ == "__main__":
    evaluate_models()
