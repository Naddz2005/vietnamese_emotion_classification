
import pandas as pd
import json

from pathlib import Path


# ==========================================
# 1. KHAI BÁO ĐƯỜNG DẪN
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. KHAI BÁO ÁNH XẠ NHÃN
# ==========================================

label2id = {
    "Anger": 0,
    "Disgust": 1,
    "Enjoyment": 2,
    "Fear": 3,
    "Other": 4,
    "Sadness": 5,
    "Surprise": 6
}

# Ánh xạ ngược từ ID sang tên cảm xúc
id2label = {
    value: key
    for key, value in label2id.items()
}


# ==========================================
# 3. KIỂM TRA ÁNH XẠ NHÃN
# ==========================================

print("========== LABEL MAPPING ==========")

for emotion, label_id in label2id.items():
    print(f"{emotion:12s} -> {label_id}")


# ==========================================
# 4. KIỂM TRA NHÃN TRONG DATASET
# ==========================================

files = [
    "train.csv",
    "validation.csv",
    "test.csv"
]

all_data = []

for file in files:

    file_path = DATA_DIR / file

    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "Emotion" not in df.columns:
        raise ValueError(
            f"File {file} không có cột Emotion"
        )

    df["split"] = file.replace(".csv", "")

    all_data.append(df)


# Gộp dữ liệu
data = pd.concat(all_data, ignore_index=True)


# Kiểm tra nhãn có nằm trong label2id không
dataset_labels = set(data["Emotion"].dropna().unique())

expected_labels = set(label2id.keys())

unknown_labels = dataset_labels - expected_labels
missing_labels = expected_labels - dataset_labels

if unknown_labels:
    raise ValueError(
        f"Phát hiện nhãn không hợp lệ: {unknown_labels}"
    )

if missing_labels:
    raise ValueError(
        f"Dataset thiếu các nhãn: {missing_labels}"
    )


# ==========================================
# 5. CHUYỂN ĐỔI NHÃN THÀNH ID
# ==========================================

data["label"] = data["Emotion"].map(label2id)


# ==========================================
# 6. THỐNG KÊ NHÃN SAU KHI MÃ HÓA
# ==========================================

print("\n========== THỐNG KÊ NHÃN ==========")

for emotion, label_id in label2id.items():

    count = (data["label"] == label_id).sum()

    print(
        f"{emotion:12s} | ID: {label_id} | "
        f"Số lượng: {count}"
    )


# ==========================================
# 7. LƯU LABEL MAPPING
# ==========================================

mapping = {
    "label2id": label2id,
    "id2label": {
        str(key): value
        for key, value in id2label.items()
    }
}

output_path = OUTPUT_DIR / "label_mapping.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        mapping,
        file,
        ensure_ascii=False,
        indent=4
    )


print("\nĐã lưu Label Mapping tại:")
print(output_path)

print("\n========== HOÀN TẤT ==========")
