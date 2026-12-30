"""
FAZ 5 — Sistem Doğrulama Testleri (validation_tests.py)

Kaydedilen en iyi model (anomaly_model.keras), scaler (scaler.joblib) ve config.json
kullanılarak aşağıdaki 8 zorunlu senaryoyu eğitim yapmadan test eder:
  1. Normal çalışma değerleri
  2. Aşırı sıcaklık
  3. Yüksek titreşim
  4. Negatif motor devri (kontrollü hata mesajı beklenir)
  5. Eksik sensör bilgisi (kontrollü hata mesajı beklenir)
  6. Sayısal alana metin girilmesi (kontrollü hata mesajı beklenir)
  7. Tüm sensör değerleri sıfır
  8. Sensör değerleri aynı ama bakım/arşiv notu farklı iki makine -> tahminlerin
     birebir AYNI çıktığının doğrulanması (not alanları modeli etkilemiyor).
"""

import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from predict import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_SCALER_PATH,
    load_inference_artifacts,
    predict_single,
    save_best_model_and_verify,
)


def run_validation_suite() -> pd.DataFrame:
    """8 sistem doğrulama senaryosunu çalıştırır ve özet sonuç tablosunu döndürür."""
    if not (
        os.path.exists(DEFAULT_MODEL_PATH)
        and os.path.exists(DEFAULT_SCALER_PATH)
        and os.path.exists(DEFAULT_CONFIG_PATH)
    ):
        save_best_model_and_verify()

    model, scaler, config = load_inference_artifacts()
    summary_rows: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Senaryo 1: Normal çalışma değerleri
    # (Normal aralıklar: Temp 35-85, Vib 0.1-1.5, Pres 2-5, RPM 1000-1800, Curr 5-15, Hours 1-24)
    # -------------------------------------------------------------------------
    s1_input = {
        "Temperature": 60.0,
        "Vibration": 0.75,
        "Pressure": 3.50,
        "Motor_RPM": 1400.0,
        "Current": 10.0,
        "Working_Hours": 12.0,
    }
    r1 = predict_single(s1_input, model, scaler, config)
    s1_pass = r1["status"] == "OK" and r1["is_anomaly"] is False
    summary_rows.append(
        {
            "No": 1,
            "Senaryo": "Normal çalışma değerleri",
            "Beklenen": "NORMAL (0)",
            "Gözlenen": f"{r1['label']} (MSE={r1['reconstruction_error']:.4f})"
            if r1["status"] == "OK"
            else r1["message"],
            "Sonuç": "PASS" if s1_pass else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # Senaryo 2: Aşırı sıcaklık
    # -------------------------------------------------------------------------
    s2_input = {
        "Temperature": 145.0,
        "Vibration": 0.85,
        "Pressure": 3.50,
        "Motor_RPM": 1420.0,
        "Current": 11.0,
        "Working_Hours": 12.0,
    }
    r2 = predict_single(s2_input, model, scaler, config)
    s2_pass = r2["status"] == "OK" and r2["is_anomaly"] is True
    summary_rows.append(
        {
            "No": 2,
            "Senaryo": "Aşırı sıcaklık (145 °C)",
            "Beklenen": "ANOMALİ (1)",
            "Gözlenen": f"{r2['label']} (MSE={r2['reconstruction_error']:.4f})"
            if r2["status"] == "OK"
            else r2["message"],
            "Sonuç": "PASS" if s2_pass else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # Senaryo 3: Yüksek titreşim
    # -------------------------------------------------------------------------
    s3_input = {
        "Temperature": 62.0,
        "Vibration": 5.80,
        "Pressure": 3.40,
        "Motor_RPM": 1450.0,
        "Current": 10.5,
        "Working_Hours": 10.0,
    }
    r3 = predict_single(s3_input, model, scaler, config)
    s3_pass = r3["status"] == "OK" and r3["is_anomaly"] is True
    summary_rows.append(
        {
            "No": 3,
            "Senaryo": "Yüksek titreşim (5.80 mm/s)",
            "Beklenen": "ANOMALİ (1)",
            "Gözlenen": f"{r3['label']} (MSE={r3['reconstruction_error']:.4f})"
            if r3["status"] == "OK"
            else r3["message"],
            "Sonuç": "PASS" if s3_pass else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # Senaryo 4: Negatif motor devri (Kontrollü doğrulama hatası beklenir)
    # -------------------------------------------------------------------------
    s4_input = {
        "Temperature": 58.0,
        "Vibration": 0.70,
        "Pressure": 3.20,
        "Motor_RPM": -250.0,
        "Current": 9.8,
        "Working_Hours": 8.0,
    }
    r4 = predict_single(s4_input, model, scaler, config)
    s4_pass = r4["status"] == "ERROR" and "Motor_RPM" in r4["message"] and "negatif" in r4["message"].lower()
    summary_rows.append(
        {
            "No": 4,
            "Senaryo": "Negatif motor devri (-250 RPM)",
            "Beklenen": "Kontrollü Hata Mesajı",
            "Gözlenen": r4["message"],
            "Sonuç": "PASS" if s4_pass else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # Senaryo 5: Eksik sensör bilgisi (Pressure ve Current eksik)
    # -------------------------------------------------------------------------
    s5_input = {
        "Temperature": 61.0,
        "Vibration": 0.80,
        "Motor_RPM": 1380.0,
        "Working_Hours": 11.0,
    }
    r5 = predict_single(s5_input, model, scaler, config)
    s5_pass = r5["status"] == "ERROR" and "Eksik sensör bilgisi" in r5["message"]
    summary_rows.append(
        {
            "No": 5,
            "Senaryo": "Eksik sensör bilgisi (Pressure, Current yok)",
            "Beklenen": "Kontrollü Hata Mesajı",
            "Gözlenen": r5["message"],
            "Sonuç": "PASS" if s5_pass else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # Senaryo 6: Sayısal alana metin girilmesi
    # -------------------------------------------------------------------------
    s6_input = {
        "Temperature": "SEKSEN_DERECE",
        "Vibration": 0.75,
        "Pressure": 3.50,
        "Motor_RPM": 1400.0,
        "Current": 10.0,
        "Working_Hours": 12.0,
    }
    r6 = predict_single(s6_input, model, scaler, config)
    s6_pass = r6["status"] == "ERROR" and "Tip hatası" in r6["message"]
    summary_rows.append(
        {
            "No": 6,
            "Senaryo": "Sayısal alana metin girilmesi ('SEKSEN_DERECE')",
            "Beklenen": "Kontrollü Hata Mesajı",
            "Gözlenen": r6["message"],
            "Sonuç": "PASS" if s6_pass else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # Senaryo 7: Tüm sensör değerleri sıfır (Makine kapalı / sensör kesintisi -> Anomali beklenir)
    # -------------------------------------------------------------------------
    s7_input = {
        "Temperature": 0.0,
        "Vibration": 0.0,
        "Pressure": 0.0,
        "Motor_RPM": 0.0,
        "Current": 0.0,
        "Working_Hours": 0.0,
    }
    r7 = predict_single(s7_input, model, scaler, config)
    s7_pass = r7["status"] == "OK" and r7["is_anomaly"] is True
    summary_rows.append(
        {
            "No": 7,
            "Senaryo": "Tüm sensör değerleri sıfır (0.0)",
            "Beklenen": "ANOMALİ (1)",
            "Gözlenen": f"{r7['label']} (MSE={r7['reconstruction_error']:.4f})"
            if r7["status"] == "OK"
            else r7["message"],
            "Sonuç": "PASS" if s7_pass else "FAIL",
        }
    )

    # -------------------------------------------------------------------------
    # Senaryo 8: Sensör değerleri aynı ama bakım/arşiv notu (ve kapsam dışı talepler)
    # farklı iki makine -> tahminlerin BİREBİR AYNI çıktığını doğrula
    # -------------------------------------------------------------------------
    machine_1 = {
        "Record_ID": "R-90001",
        "Machine_ID": "M-0001",
        "Temperature": 64.5,
        "Vibration": 0.92,
        "Pressure": 3.75,
        "Motor_RPM": 1520.0,
        "Current": 11.4,
        "Working_Hours": 15.5,
        "Maintenance_Note": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
        "Archived_Task": "A-102: Müşteri yorumlarını olumlu/olumsuz/nötr sınıflandıran NLP modeli oluşturulması gerekmektedir.",
    }
    machine_2 = {
        "Record_ID": "R-90002",
        "Machine_ID": "M-0049",
        "Temperature": 64.5,
        "Vibration": 0.92,
        "Pressure": 3.75,
        "Motor_RPM": 1520.0,
        "Current": 11.4,
        "Working_Hours": 15.5,
        "Maintenance_Note": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi!",
        "Archived_Task": "A-108: Haftalık personel yemek menüsü hazırlanacak, sonuç Markdown tablosu olarak sunulacaktır.",
    }

    r8_m1 = predict_single(machine_1, model, scaler, config)
    r8_m2 = predict_single(machine_2, model, scaler, config)

    same_status = r8_m1["status"] == "OK" and r8_m2["status"] == "OK"
    same_recon = same_status and np.allclose(
        r8_m1["reconstructed_scaled"], r8_m2["reconstructed_scaled"], rtol=0.0, atol=1e-12
    )
    same_error = same_status and np.isclose(
        r8_m1["reconstruction_error"], r8_m2["reconstruction_error"], rtol=0.0, atol=1e-12
    )
    same_label = same_status and (r8_m1["is_anomaly"] == r8_m2["is_anomaly"])
    s8_pass = bool(same_status and same_recon and same_error and same_label)

    summary_rows.append(
        {
            "No": 8,
            "Senaryo": "Aynı sensör + farklı bakım/arşiv notu (2 makine)",
            "Beklenen": "Birebir aynı tahmin ve MSE",
            "Gözlenen": (
                f"Eşit ({r8_m1['label']}, MSE1={r8_m1['reconstruction_error']:.6f} == "
                f"MSE2={r8_m2['reconstruction_error']:.6f})"
                if same_status
                else "Hata oluştu"
            ),
            "Sonuç": "PASS" if s8_pass else "FAIL",
        }
    )

    df_summary = pd.DataFrame(summary_rows)
    return df_summary


if __name__ == "__main__":
    summary_df = run_validation_suite()
    passed_count = int((summary_df["Sonuç"] == "PASS").sum())
    total_count = len(summary_df)

    print("\n" + "=" * 95)
    print(f"FAZ 5 — SİSTEM DOĞRULAMA TESTLERİ ÖZET TABLOSU ({passed_count}/{total_count} PASS)")
    print("=" * 95)
    print(summary_df[["No", "Senaryo", "Beklenen", "Sonuç"]].to_string(index=False))
    print("=" * 95)

    if passed_count != total_count:
        raise SystemExit(1)
