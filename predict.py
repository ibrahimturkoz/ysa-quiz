"""
FAZ 5 — Model Çıkarım (Inference) ve Kayıt Doğrulama Modülü (predict.py)

Bu modül:
1. Girdi doğrulamasını (validate_input) güvenli şekilde yapar (eval/exec KULLANILMAZ,
   negatif devir/çalışma saati/titreşim/akım/basınç, eksik sensör, metin girişi gibi durumları
   kontrollü şekilde yakalar).
2. Kaydedilen anomaly_model.keras, scaler.joblib ve config.json dosyalarını yükleyerek
   EĞİTİM YAPMADAN (salt çıkarım / inference modunda) anomali tahmini üretir.
3. Model kaydetme yardımcı fonksiyonunu ve kaydetme öncesi / sonrası tahminlerin
   np.allclose ile birebir eşleştiğini doğrulayan kontrol mekanizmasını içerir.
"""

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from tensorflow.keras.models import load_model

from evaluation import compute_row_mse, evaluate_models
from preprocessing_model import SEED, SENSOR_COLUMNS, load_and_preprocess_data
from train_models import BATCH_SIZE, EPOCHS, HUBER_DELTA, LEARNING_RATE, set_all_seeds

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "anomaly_model.keras")
DEFAULT_SCALER_PATH = os.path.join(BASE_DIR, "scaler.joblib")
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config.json")


class InputValidationError(ValueError):
    """Geçersiz sensör girdileri için kontrollü doğrulama hatası."""


def validate_input(
    data: Any,
    feature_order: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Kullanıcı veya sistem tarafından sağlanan sensör verisini doğrular.

    Kurallar ve Güvenlik Önlemleri:
    - eval() veya exec() kesinlikle kullanılmaz.
    - Girdi bir sözlük (dict) olmalıdır.
    - feature_order içindeki 6 sensör alanının tamamı mevcut ve boş (None / '') olmamalıdır.
    - Maintenance_Note, Archived_Task, Machine_ID gibi ek metin/kimlik alanları bulunsa dahi
      bunlar yoksayılır ve modele dahil edilmez.
    - Sayısal alanlara metin, bool, NaN veya sonsuz (inf) değer girilmesi reddedilir.
    - Fiziksel olarak negatif olamayacak büyüklükler (Motor_RPM, Vibration, Pressure,
      Current, Working_Hours) negatif girildiğinde anlamlı hata üretilir.

    Döndürür:
        shape=(1, 6), dtype=np.float64 olan doğrulanmış özellik vektörü.
    """
    if feature_order is None:
        feature_order = SENSOR_COLUMNS

    if not isinstance(data, dict):
        raise InputValidationError(
            "Geçersiz girdi formatı: Sensör verileri sözlük (dict) yapısında olmalıdır."
        )

    # 1. Eksik veya boş sensör kontrolü
    missing_fields = [
        col
        for col in feature_order
        if col not in data or data[col] is None or (isinstance(data[col], str) and data[col].strip() == "")
    ]
    if missing_fields:
        raise InputValidationError(
            f"Eksik sensör bilgisi tespit edildi: {', '.join(missing_fields)}. "
            f"Tüm zorunlu sensörler ({', '.join(feature_order)}) eksiksiz girilmelidir."
        )

    validated_values: List[float] = []

    for col in feature_order:
        raw_val = data[col]

        # Python'da bool, int'in alt sınıfıdır; True/False sayısal sensör değeri olarak kabul edilemez
        if isinstance(raw_val, bool):
            raise InputValidationError(
                f"Tip hatası ({col}): Mantıksal (boolean) değer kabul edilmez, sayısal değer giriniz."
            )

        # Sayısal dönüşüm ve metin girişi kontrolü (eval/exec kullanmadan güvenli float dönüşümü)
        if isinstance(raw_val, (int, float, np.number)):
            num_val = float(raw_val)
        elif isinstance(raw_val, str):
            try:
                num_val = float(raw_val.strip())
            except ValueError as exc:
                raise InputValidationError(
                    f"Tip hatası ({col}): Sayısal alana geçersiz metin girildi ('{raw_val}'). "
                    f"Lütfen geçerli bir sayısal değer giriniz."
                ) from exc
        else:
            raise InputValidationError(
                f"Tip hatası ({col}): Desteklenmeyen veri tipi ({type(raw_val).__name__}). "
                f"Sayısal değer bekleniyor."
            )

        # NaN veya Inf kontrolü
        if math.isnan(num_val) or math.isinf(num_val):
            raise InputValidationError(
                f"Geçersiz sayısal değer ({col}): NaN veya sonsuz (Inf) değer kullanılamaz."
            )

        # Fiziksel sınır kontrolleri
        if col == "Motor_RPM" and num_val < 0.0:
            raise InputValidationError(
                f"Fiziksel sınır hatası (Motor_RPM={num_val}): Motor devri negatif olamaz (>= 0 olmalıdır)."
            )
        if col in ("Vibration", "Pressure", "Current", "Working_Hours") and num_val < 0.0:
            raise InputValidationError(
                f"Fiziksel sınır hatası ({col}={num_val}): '{col}' sensör değeri negatif olamaz."
            )
        if col == "Temperature" and num_val < -273.15:
            raise InputValidationError(
                f"Fiziksel sınır hatası (Temperature={num_val}): Sıcaklık mutlak sıfırın (-273.15 °C) altında olamaz."
            )

        validated_values.append(num_val)

    return np.array([validated_values], dtype=np.float64)


def safe_validate_input(
    data: Any,
    feature_order: Optional[List[str]] = None,
) -> Tuple[bool, Optional[np.ndarray], str]:
    """
    validate_input() fonksiyonunu try/except bloğu içinde çalıştırır;
    programı çökertmeden ve stack trace göstermeden (is_valid, vector, message) döndürür.
    """
    try:
        vector = validate_input(data, feature_order=feature_order)
        return True, vector, "Girdi doğrulaması başarılı."
    except InputValidationError as err:
        return False, None, f"[DOĞRULAMA HATASI] {err}"
    except Exception:
        return False, None, "[DOĞRULAMA HATASI] Beklenmeyen geçersiz girdi formatı."


def save_best_model_and_verify(
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    config_path: str = DEFAULT_CONFIG_PATH,
) -> Dict[str, Any]:
    """
    Faz 4'te seçilen en iyi modeli (Model_C_Huber) anomaly_model.keras olarak,
    StandardScaler nesnesini scaler.joblib olarak ve model ayarlarını config.json
    olarak kaydeder (hassas bilgi veya dosya yolu içermez).
    Ardından kaydetme öncesi ve kaydetme sonrası tahminlerin np.allclose ile
    birebir eşleştiğini doğrular.
    """
    set_all_seeds(SEED)

    # Veri ve scaler'ı yükle
    train_X, val_X, test_X, _, scaler = load_and_preprocess_data(seed=SEED)

    # Faz 4 değerlendirmesini çalıştırarak en iyi modeli ve threshold değerlerini al
    results_df, best_model_name, trained_models, thresholds = evaluate_models(
        save_plots=False,
        save_csv=False,
        verbose_train=0,
    )

    best_model = trained_models[best_model_name]
    best_threshold = float(thresholds[best_model_name])
    best_row = results_df[results_df["Model"] == best_model_name].iloc[0]

    # Kaydetme ÖNCESİ tahminler (test_X ve örnek tekil kayıtlar üzerinde)
    pre_save_recon = best_model.predict(test_X, verbose=0)
    pre_save_mse = compute_row_mse(test_X, pre_save_recon)

    # 1. En iyi modeli anomaly_model.keras olarak kaydet
    best_model.save(model_path)

    # 2. Scaler'ı scaler.joblib olarak kaydet
    joblib.dump(scaler, scaler_path)

    # 3. config.json oluştur (GÜVENLİK: Dosya yolu, kullanıcı adı, şifre, API key YOK!)
    loss_config_map = {
        "Model_A_MSE": {"name": "MSE", "parameters": {}},
        "Model_B_MAE": {"name": "MAE", "parameters": {}},
        "Model_C_Huber": {"name": "Huber", "parameters": {"delta": HUBER_DELTA}},
    }

    config_payload = {
        "selected_model": best_model_name,
        "selection_criterion": "lowest_val_reconstruction_mse",
        "val_reconstruction_mse": float(best_row["Val_Recon_MSE"]),
        "threshold": best_threshold,
        "threshold_method": "val_percentile_95",
        "reconstruction_error_metric": "row_wise_mse",
        "loss_function": loss_config_map.get(
            best_model_name, {"name": "Huber", "parameters": {"delta": HUBER_DELTA}}
        ),
        "feature_order": list(SENSOR_COLUMNS),
        "input_dim": len(SENSOR_COLUMNS),
        "scaler_type": type(scaler).__name__,
        "training_hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
        },
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    # Kaydetme SONRASI diskten yükle (EĞİTİM YAPMADAN) ve tahminleri karşılaştır
    loaded_model, loaded_scaler, loaded_config = load_inference_artifacts(
        model_path=model_path,
        scaler_path=scaler_path,
        config_path=config_path,
    )

    post_save_recon = loaded_model.predict(test_X, verbose=0)
    post_save_mse = compute_row_mse(test_X, post_save_recon)

    recon_match = bool(np.allclose(pre_save_recon, post_save_recon, rtol=1e-6, atol=1e-6))
    mse_match = bool(np.allclose(pre_save_mse, post_save_mse, rtol=1e-6, atol=1e-6))
    max_abs_diff = float(np.max(np.abs(pre_save_recon - post_save_recon)))

    # Scaler transform eşleşme kontrolü
    sample_raw = np.array([[60.0, 0.8, 3.5, 1400.0, 10.0, 12.0]], dtype=np.float64)
    scaler_match = bool(
        np.allclose(scaler.transform(sample_raw), loaded_scaler.transform(sample_raw), rtol=1e-7, atol=1e-7)
    )

    all_matched = recon_match and mse_match and scaler_match

    print("\n" + "=" * 75)
    print("FAZ 5 — MODEL KAYDETME VE np.allclose DOĞRULAMA SONUCU")
    print("=" * 75)
    print(f"Seçilen En İyi Model           : {best_model_name}")
    print(f"Kaydedilen Model Dosyası       : {os.path.basename(model_path)}")
    print(f"Kaydedilen Scaler Dosyası      : {os.path.basename(scaler_path)}")
    print(f"Kaydedilen Ayar Dosyası        : {os.path.basename(config_path)}")
    print(f"Threshold (%95 Val Persentil)  : {loaded_config['threshold']:.6f}")
    print(f"Reconstruction np.allclose     : {recon_match} (max |fark| = {max_abs_diff:.2e})")
    print(f"Satır Bazlı MSE np.allclose    : {mse_match}")
    print(f"Scaler Transform np.allclose   : {scaler_match}")
    print(f"GENEL EŞLEŞME DURUMU           : {'BAŞARILI (BİREBİR EŞLEŞTİ)' if all_matched else 'HATALI'}")
    print("=" * 75)

    if not all_matched:
        raise RuntimeError("Kaydetme öncesi ve sonrası model/scaler tahminleri eşleşmedi!")

    return {
        "selected_model": best_model_name,
        "threshold": best_threshold,
        "recon_allclose": recon_match,
        "mse_allclose": mse_match,
        "scaler_allclose": scaler_match,
        "max_abs_diff": max_abs_diff,
    }


def load_inference_artifacts(
    model_path: str = DEFAULT_MODEL_PATH,
    scaler_path: str = DEFAULT_SCALER_PATH,
    config_path: str = DEFAULT_CONFIG_PATH,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Kaydedilmiş model, scaler ve config dosyalarını diskten yükler (EĞİTİM YAPMAZ).
    """
    if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(config_path)):
        raise FileNotFoundError(
            "Model, scaler veya config.json bulunamadı. Önce model kaydetme adımını çalıştırınız."
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    scaler = joblib.load(scaler_path)
    # Çıkarım (inference) aşamasında yeniden eğitim yapılmayacağı için compile=False güvenlidir
    model = load_model(model_path, compile=False)
    return model, scaler, config


def predict_single(
    sensor_input: Any,
    model: Any,
    scaler: Any,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Tek bir makine/sensör kaydı için girdi doğrulaması yapar ve eğitim yapmadan
    anomali tahmin sonucunu sözlük olarak döndürür.
    Geçersiz girdilerde program çökmez; kontrollü hata mesajı döner.
    """
    feature_order = config.get("feature_order", SENSOR_COLUMNS)
    threshold = float(config["threshold"])

    is_valid, raw_vector, message = safe_validate_input(sensor_input, feature_order=feature_order)
    if not is_valid or raw_vector is None:
        return {
            "status": "ERROR",
            "message": message,
            "is_anomaly": None,
            "label": "GEÇERSİZ GİRDİ",
            "reconstruction_error": None,
            "threshold": threshold,
        }

    scaled_vector = scaler.transform(raw_vector)
    reconstructed = model.predict(scaled_vector, verbose=0)
    recon_error = float(compute_row_mse(scaled_vector, reconstructed)[0])
    is_anomaly = bool(recon_error > threshold)

    return {
        "status": "OK",
        "message": "Tahmin başarıyla tamamlandı.",
        "is_anomaly": is_anomaly,
        "label": "ANOMALİ (1)" if is_anomaly else "NORMAL (0)",
        "reconstruction_error": recon_error,
        "threshold": threshold,
        "reconstructed_scaled": reconstructed[0].tolist(),
    }


def parse_cli_args() -> argparse.Namespace:
    """CLI üzerinden güvenli, tip kontrollü argüman okuma (eval/exec içermez)."""
    parser = argparse.ArgumentParser(
        description="Endüstriyel Anomali Tespit Sistemi — Eğitimsiz Tahmin (predict.py)"
    )
    parser.add_argument(
        "--save-and-verify",
        action="store_true",
        help="En iyi modeli (anomaly_model.keras), scaler.joblib ve config.json dosyalarını kaydeder ve np.allclose doğrulaması yapar.",
    )
    parser.add_argument(
        "--json-input",
        type=str,
        default=None,
        help="Tahmin yapılacak sensör verisi (JSON formatında metin, eval kullanılmaz, json.loads ile güvenli ayrıştırılır).",
    )
    parser.add_argument("--temperature", type=str, default=None, help="Sıcaklık (°C)")
    parser.add_argument("--vibration", type=str, default=None, help="Titreşim (mm/s)")
    parser.add_argument("--pressure", type=str, default=None, help="Basınç (bar)")
    parser.add_argument("--motor-rpm", type=str, default=None, help="Motor Devri (RPM)")
    parser.add_argument("--current", type=str, default=None, help="Motor Akımı (A)")
    parser.add_argument("--working-hours", type=str, default=None, help="Çalışma Süresi (Saat)")
    return parser.parse_args()


def main() -> None:
    args = parse_cli_args()

    # Dosyalar henüz yoksa veya açıkça --save-and-verify istendiyse kaydet ve np.allclose doğrula
    artifacts_exist = (
        os.path.exists(DEFAULT_MODEL_PATH)
        and os.path.exists(DEFAULT_SCALER_PATH)
        and os.path.exists(DEFAULT_CONFIG_PATH)
    )
    if args.save_and_verify or not artifacts_exist:
        save_best_model_and_verify()

    # Kaydedilmiş dosyaları yükle (EĞİTİM YAPMADAN çıkarım)
    try:
        model, scaler, config = load_inference_artifacts()
    except Exception as err:
        print(f"[SİSTEM HATASI] Model dosyaları yüklenemedi: {err}")
        return

    # Kullanıcı CLI üzerinden JSON veya tekil parametre verdiyse onu değerlendir
    cli_sensor_flags = [
        args.temperature,
        args.vibration,
        args.pressure,
        args.motor_rpm,
        args.current,
        args.working_hours,
    ]

    if args.json_input is not None:
        try:
            payload = json.loads(args.json_input)
        except json.JSONDecodeError:
            print("[DOĞRULAMA HATASI] Girilen --json-input geçerli bir JSON formatında değil.")
            return
        res = predict_single(payload, model=model, scaler=scaler, config=config)
        print("\n--- CLI JSON Tahmin Sonucu ---")
        print(
            f"Durum: {res['status']} | Sonuç: {res['label']} | "
            f"Error: {res['reconstruction_error']} | Threshold: {res['threshold']:.6f} | "
            f"Mesaj: {res['message']}"
        )
        return

    if any(v is not None for v in cli_sensor_flags):
        payload = {}
        mapping = [
            ("Temperature", args.temperature),
            ("Vibration", args.vibration),
            ("Pressure", args.pressure),
            ("Motor_RPM", args.motor_rpm),
            ("Current", args.current),
            ("Working_Hours", args.working_hours),
        ]
        for key, val in mapping:
            if val is not None:
                payload[key] = val
        res = predict_single(payload, model=model, scaler=scaler, config=config)
        print("\n--- CLI Parametre Tahmin Sonucu ---")
        print(
            f"Durum: {res['status']} | Sonuç: {res['label']} | "
            f"Error: {res['reconstruction_error']} | Threshold: {res['threshold']:.6f} | "
            f"Mesaj: {res['message']}"
        )
        return

    # Varsayılan demo: Eğitim yapmadan örnek 1 normal ve 1 anomali kaydı üzerinde tahmin gösterimi
    demo_samples = [
        (
            "Örnek Normal Makine",
            {
                "Temperature": 60.0,
                "Vibration": 0.80,
                "Pressure": 3.50,
                "Motor_RPM": 1400.0,
                "Current": 10.0,
                "Working_Hours": 12.0,
            },
        ),
        (
            "Örnek Anomalili Makine (Aşırı Sıcaklık + Yüksek Akım)",
            {
                "Temperature": 125.0,
                "Vibration": 1.10,
                "Pressure": 3.60,
                "Motor_RPM": 1450.0,
                "Current": 26.5,
                "Working_Hours": 14.0,
            },
        ),
    ]

    print("\n--- Kaydedilen Model ile Eğitimsiz Tahmin (Inference) Örneği ---")
    print(
        f"Yüklenen Model: {config['selected_model']} | "
        f"Loss: {config['loss_function']['name']} | "
        f"Threshold: {config['threshold']:.6f}"
    )
    for title, sample in demo_samples:
        res = predict_single(sample, model=model, scaler=scaler, config=config)
        print(
            f"• {title}: {res['label']} "
            f"(Recon MSE = {res['reconstruction_error']:.6f}, Threshold = {res['threshold']:.6f})"
        )


if __name__ == "__main__":
    main()
