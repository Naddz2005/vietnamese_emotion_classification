
import pandas as pd
import py_vncorenlp

from pathlib import Path
from transformers import AutoTokenizer


# ==================================================
# 1. KHAI BÁO ĐƯỜNG DẪN
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models" / "vncorenlp"
OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Thư mục dữ liệu:", DATA_DIR)
print("Thư mục dữ liệu tồn tại:", DATA_DIR.exists())


# ==================================================
# 2. KHỞI TẠO VNCORENLP
# ==================================================

print("\nĐang khởi tạo VnCoreNLP...")

segmenter = py_vncorenlp.VnCoreNLP(
    annotators=["wseg"],
    save_dir=str(MODEL_DIR.resolve())
)


# ==================================================
# 3. TẢI PHOBERT TOKENIZER
# ==================================================

print("\nĐang tải PhoBERT Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "vinai/phobert-base",
    use_fast=False
)

print("Khởi tạo thành công!")


# ==================================================
# 4. ĐỌC VÀ GỘP DỮ LIỆU
# ==================================================

print("\nĐang đọc dữ liệu...")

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

    # Kiểm tra cột cần thiết
    if "Sentence" not in df.columns:
        raise ValueError(
            f"File {file} không có cột Sentence"
        )

    # Ghi nhận tập dữ liệu
    df["split"] = file.replace(".csv", "")

    all_data.append(df)

# QUAN TRỌNG:
# Gộp 3 DataFrame thành một DataFrame duy nhất
data = pd.concat(all_data, ignore_index=True)

print("Đọc dữ liệu thành công!")
print("Tổng số câu:", len(data))


# ==================================================
# 5. TÁCH TỪ VÀ ĐẾM TOKEN
# ==================================================

token_lengths = []

print("\nĐang phân tích độ dài token...")

for i, sentence in enumerate(data["Sentence"]):

    # Kiểm tra dữ liệu rỗng
    if pd.isna(sentence):
        raise ValueError(
            f"Phát hiện câu bị thiếu tại dòng {i}"
        )

    # Tách từ bằng VnCoreNLP
    segmented = segmenter.word_segment(str(sentence))

    # Chuyển kết quả thành chuỗi
    segmented_text = " ".join(segmented)

    # Tokenize bằng PhoBERT
    input_ids = tokenizer.encode(
        segmented_text,
        add_special_tokens=True,
        truncation=False
    )

    # Lưu số lượng token
    token_lengths.append(len(input_ids))

    # Hiển thị tiến độ
    if (i + 1) % 500 == 0:
        print(
            f"Đã xử lý {i + 1}/{len(data)} câu"
        )


# Thêm cột độ dài token vào DataFrame
data["token_length"] = token_lengths

print("\nHoàn thành phân tích độ dài token!")


# ==================================================
# 6. THỐNG KÊ ĐỘ DÀI TOKEN
# ==================================================

print("\n========== THỐNG KÊ ĐỘ DÀI TOKEN ==========")

print(data["token_length"].describe())


# ==================================================
# 7. THỐNG KÊ CÁC PHÂN VỊ
# ==================================================

print("\n========== CÁC PHÂN VỊ ==========")

for p in [50, 75, 90, 95, 99, 100]:

    value = data["token_length"].quantile(p / 100)

    print(f"P{p}: {value:.0f}")


# ==================================================
# 8. KIỂM TRA TỶ LỆ VƯỢT GIỚI HẠN
# ==================================================

print("\n========== TỶ LỆ VƯỢT GIỚI HẠN ==========")

for limit in [128, 256]:

    count = (data["token_length"] > limit).sum()

    percentage = count / len(data) * 100

    print(
        f"Max length {limit}: "
        f"{count} câu ({percentage:.2f}%) vượt giới hạn"
    )


# ==================================================
# 9. THỐNG KÊ THEO TỪNG TẬP DỮ LIỆU
# ==================================================

print("\n========== THỐNG KÊ THEO TẬP DỮ LIỆU ==========")

split_stats = data.groupby("split")["token_length"].agg(
    ["count", "mean", "median", "min", "max"]
)

print(split_stats)


# ==================================================
# 10. LƯU KẾT QUẢ
# ==================================================

output_path = OUTPUT_DIR / "token_length_analysis.csv"

data.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu kết quả tại:")
print(output_path)

print("\n========== HOÀN TẤT ==========")
