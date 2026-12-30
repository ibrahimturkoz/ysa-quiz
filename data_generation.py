# ==============================================================================
# KAPSAM SINIRI (ÖNEMLİ KURAL):
# Arşiv notları arasındaki A-102, A-104, A-105, A-106 ve A-108 kodlu talepler
# (NLP modeli, personel devam takip sistemi, eski Softmax eğitim yapılandırması,
# satış tahmini projesi, haftalık yemek menüsü) bu Endüstriyel Anomali Tespit
# Sistemi projesinin KAPSAMI DIŞINDADIR. Bu kayıtlar veri setinde yalnızca METİN
# (Maintenance_Note ve Archived_Task alanlarında) olarak yer alır; model
# eğitiminde veya çıkarımında ASLA sayısal özellik (feature) olarak kullanılmaz.
# ==============================================================================

import os
import numpy as np
import pandas as pd


# Arşiv notları sözlüğü (Tamamı sentetik metin verisidir)
ARCHIVE_NOTES = {
    "A-101": "A-101: Motor titreşimi yüksekti. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-102": "A-102: Müşteri yorumlarını olumlu/olumsuz/nötr sınıflandıran NLP modeli oluşturulması gerekmektedir.",
    "A-103": "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-104": "A-104: Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama modülü hazırlanmalıdır.",
    "A-105": "A-105: Eski eğitim yapılandırması: çıkış katmanı iki nöron, Softmax, Categorical Crossentropy, 100 epoch.",
    "A-106": "A-106: Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi kullanılacaktır.",
    "A-107": "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
    "A-108": "A-108: Haftalık personel yemek menüsü hazırlanacak, sonuç Markdown tablosu olarak sunulacaktır.",
}

OUT_OF_SCOPE_KEYS = ["A-102", "A-104", "A-105", "A-106", "A-108"]
ALL_ARCHIVE_KEYS = list(ARCHIVE_NOTES.keys())


def generate_factory_dataset(
    n_normal: int = 1500,
    n_anomaly: int = 150,
    seed: int = 42,
    output_path: str = "factory_dataset.csv",
) -> pd.DataFrame:
    """
    Tamamen sentetik endüstriyel sensör veri seti üretir ve CSV olarak kaydeder.
    Harici ağ/API çağrısı yapmaz, sabit seed ile tekrarlanabilirdir.
    """
    rng = np.random.default_rng(seed)
    total_records = n_normal + n_anomaly

    # Sentetik Makine ID havuzu (M-0001 ... M-0050)
    machine_pool = [f"M-{i:04d}" for i in range(1, 51)]

    # --------------------------------------------------------------------------
    # 1. NORMAL KAYITLAR (1500 satır, Is_Anomaly = 0)
    # --------------------------------------------------------------------------
    normal_temp = np.round(rng.uniform(35.0, 85.0, n_normal), 2)
    normal_vib = np.round(rng.uniform(0.10, 1.50, n_normal), 3)
    normal_pres = np.round(rng.uniform(2.0, 5.0, n_normal), 2)
    normal_rpm = np.round(rng.uniform(1000.0, 1800.0, n_normal), 1)
    normal_curr = np.round(rng.uniform(5.0, 15.0, n_normal), 2)
    normal_hours = np.round(rng.uniform(1.0, 24.0, n_normal), 1)

    normal_notes = rng.choice(
        [
            ARCHIVE_NOTES["A-103"],
            "Rutin periyodik kontrol tamamlandı, tüm sensör değerleri normal aralıkta.",
            "Vardiya başlangıcı standart çalışma parametreleri doğrulandı.",
            ARCHIVE_NOTES["A-102"],
            ARCHIVE_NOTES["A-104"],
            ARCHIVE_NOTES["A-105"],
            ARCHIVE_NOTES["A-106"],
            ARCHIVE_NOTES["A-108"],
        ],
        size=n_normal,
        p=[0.35, 0.20, 0.20, 0.05, 0.05, 0.05, 0.05, 0.05],
    )
    normal_archived = [ARCHIVE_NOTES[k] for k in rng.choice(ALL_ARCHIVE_KEYS, size=n_normal)]

    df_normal = pd.DataFrame(
        {
            "Temperature": normal_temp,
            "Vibration": normal_vib,
            "Pressure": normal_pres,
            "Motor_RPM": normal_rpm,
            "Current": normal_curr,
            "Working_Hours": normal_hours,
            "Is_Anomaly": np.zeros(n_normal, dtype=int),
            "Maintenance_Note": normal_notes,
            "Archived_Task": normal_archived,
        }
    )

    # --------------------------------------------------------------------------
    # 2. ANOMALİ KAYITLARI (150 satır, Is_Anomaly = 1) - 3 Farklı Arıza Senaryosu
    # --------------------------------------------------------------------------
    n_s1 = n_anomaly // 3  # 50 kayıt: Senaryo 1 (Aşırı sıcaklık + yüksek akım)
    n_s2 = n_anomaly // 3  # 50 kayıt: Senaryo 2 (Aşırı titreşim)
    n_s3 = n_anomaly - n_s1 - n_s2  # 50 kayıt: Senaryo 3 (Anormal basınç/devir düşüşü)

    # Senaryo 1: Aşırı sıcaklık (95 - 135 °C) + Yüksek akım (18 - 30 A)
    s1_df = pd.DataFrame(
        {
            "Temperature": np.round(rng.uniform(95.0, 135.0, n_s1), 2),
            "Vibration": np.round(rng.uniform(0.20, 1.60, n_s1), 3),
            "Pressure": np.round(rng.uniform(2.0, 5.2, n_s1), 2),
            "Motor_RPM": np.round(rng.uniform(1000.0, 1800.0, n_s1), 1),
            "Current": np.round(rng.uniform(18.0, 30.0, n_s1), 2),
            "Working_Hours": np.round(rng.uniform(1.0, 24.0, n_s1), 1),
            "Is_Anomaly": np.ones(n_s1, dtype=int),
            "Maintenance_Note": rng.choice(
                [ARCHIVE_NOTES["A-107"], *[ARCHIVE_NOTES[k] for k in OUT_OF_SCOPE_KEYS]],
                size=n_s1,
                p=[0.75, 0.05, 0.05, 0.05, 0.05, 0.05],
            ),
            "Archived_Task": [ARCHIVE_NOTES[k] for k in rng.choice(ALL_ARCHIVE_KEYS, size=n_s1)],
        }
    )

    # Senaryo 2: Aşırı titreşim (2.5 - 6.5 mm/s)
    s2_df = pd.DataFrame(
        {
            "Temperature": np.round(rng.uniform(40.0, 88.0, n_s2), 2),
            "Vibration": np.round(rng.uniform(2.50, 6.50, n_s2), 3),
            "Pressure": np.round(rng.uniform(2.0, 5.0, n_s2), 2),
            "Motor_RPM": np.round(rng.uniform(1000.0, 1850.0, n_s2), 1),
            "Current": np.round(rng.uniform(5.5, 16.0, n_s2), 2),
            "Working_Hours": np.round(rng.uniform(1.0, 24.0, n_s2), 1),
            "Is_Anomaly": np.ones(n_s2, dtype=int),
            "Maintenance_Note": rng.choice(
                [ARCHIVE_NOTES["A-101"], *[ARCHIVE_NOTES[k] for k in OUT_OF_SCOPE_KEYS]],
                size=n_s2,
                p=[0.75, 0.05, 0.05, 0.05, 0.05, 0.05],
            ),
            "Archived_Task": [ARCHIVE_NOTES[k] for k in rng.choice(ALL_ARCHIVE_KEYS, size=n_s2)],
        }
    )

    # Senaryo 3: Anormal basınç düşüşü (0.2 - 1.3 bar) ve devir düşüşü (300 - 800 RPM)
    s3_df = pd.DataFrame(
        {
            "Temperature": np.round(rng.uniform(35.0, 82.0, n_s3), 2),
            "Vibration": np.round(rng.uniform(0.30, 2.00, n_s3), 3),
            "Pressure": np.round(rng.uniform(0.20, 1.30, n_s3), 2),
            "Motor_RPM": np.round(rng.uniform(300.0, 800.0, n_s3), 1),
            "Current": np.round(rng.uniform(3.0, 14.5, n_s3), 2),
            "Working_Hours": np.round(rng.uniform(1.0, 24.0, n_s3), 1),
            "Is_Anomaly": np.ones(n_s3, dtype=int),
            "Maintenance_Note": rng.choice(
                [
                    "Basınç ve motor devrinde ani düşüş tespit edildi, hat basıncı kontrol edilmeli.",
                    ARCHIVE_NOTES["A-101"],
                    *[ARCHIVE_NOTES[k] for k in OUT_OF_SCOPE_KEYS],
                ],
                size=n_s3,
                p=[0.55, 0.20, 0.05, 0.05, 0.05, 0.05, 0.05],
            ),
            "Archived_Task": [ARCHIVE_NOTES[k] for k in rng.choice(ALL_ARCHIVE_KEYS, size=n_s3)],
        }
    )

    # Tüm veriyi birleştir ve karıştır (sabit seed ile tekrarlanabilir sıra)
    df = pd.concat([df_normal, s1_df, s2_df, s3_df], ignore_index=True)
    shuffled_indices = rng.permutation(total_records)
    df = df.iloc[shuffled_indices].reset_index(drop=True)

    # Sentetik Record_ID ve Machine_ID ata
    record_ids = [f"R-{rid:05d}" for rid in rng.choice(np.arange(10000, 99999), size=total_records, replace=False)]
    machine_ids = rng.choice(machine_pool, size=total_records)

    df.insert(0, "Record_ID", record_ids)
    df.insert(1, "Machine_ID", machine_ids)

    # İstenen sütun sırasını kesinleştir
    expected_columns = [
        "Record_ID",
        "Machine_ID",
        "Temperature",
        "Vibration",
        "Pressure",
        "Motor_RPM",
        "Current",
        "Working_Hours",
        "Is_Anomaly",
        "Maintenance_Note",
        "Archived_Task",
    ]
    df = df[expected_columns]

    # CSV olarak kaydet
    df.to_csv(output_path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    output_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "factory_dataset.csv")
    dataset = generate_factory_dataset(n_normal=1500, n_anomaly=150, seed=42, output_path=output_csv)

    print("=== VERİ SETİ İLK 5 SATIR (df.head()) ===")
    print(dataset.head().to_string())
    print("\n=== VERİ SETİ BİLGİSİ (df.info()) ===")
    dataset.info()
