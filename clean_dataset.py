
import pandas as pd
from pathlib import Path

RAW_DIR = Path("dataset/raw")
PROCESSED_DIR = Path("dataset/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Đọc dữ liệu gốc
train = pd.read_csv(RAW_DIR / "train.csv", encoding="utf-8-sig")
validation = pd.read_csv(
    RAW_DIR / "validation.csv", encoding="utf-8-sig"
)
test = pd.read_csv(RAW_DIR / "test.csv", encoding="utf-8-sig")

print("=" * 60)
print("BẮT ĐẦU LÀM SẠCH DỮ LIỆU")
print("=" * 60)

# 1. Loại bỏ câu trùng nhưng cùng nhãn trong từng tập
train = train.drop_duplicates(
    subset=["Sentence", "Emotion"],
    keep="first"
).copy()

validation = validation.drop_duplicates(
    subset=["Sentence", "Emotion"],
    keep="first"
).copy()

test = test.drop_duplicates(
    subset=["Sentence", "Emotion"],
    keep="first"
).copy()

print("\nĐã loại bỏ các bản ghi trùng hoàn toàn.")

# 2. Loại bỏ câu có nhiều nhãn khác nhau trong Train
label_counts = train.groupby("Sentence")["Emotion"].nunique()

conflicting_sentences = label_counts[
    label_counts > 1
].index

print("\nCác câu có nhãn mâu thuẫn:")
for sentence in conflicting_sentences:
    print(sentence)

train = train[
    ~train["Sentence"].isin(conflicting_sentences)
].copy()

print(
    f"Số câu có nhãn mâu thuẫn đã loại bỏ: "
    f"{len(conflicting_sentences)}"
)

# 3. Loại câu xuất hiện ở cả Train và Validation khỏi Train
validation_sentences = set(validation["Sentence"])

overlap = set(train["Sentence"]) & validation_sentences

train = train[
    ~train["Sentence"].isin(overlap)
].copy()

print(
    f"Số câu trùng Train - Validation đã loại khỏi Train: "
    f"{len(overlap)}"
)

# 4. Lưu dữ liệu đã làm sạch
train.to_csv(
    PROCESSED_DIR / "train.csv",
    index=False,
    encoding="utf-8-sig"
)

validation.to_csv(
    PROCESSED_DIR / "validation.csv",
    index=False,
    encoding="utf-8-sig"
)

test.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False,
    encoding="utf-8-sig"
)

# 5. Thống kê kết quả
print("\n" + "=" * 60)
print("KẾT QUẢ SAU KHI LÀM SẠCH")
print("=" * 60)

for name, df in {
    "Train": train,
    "Validation": validation,
    "Test": test
}.items():
    print(f"\n{name}:")
    print(f"Số mẫu: {len(df)}")
    print(f"Số câu trùng: {df['Sentence'].duplicated().sum()}")
    print(df["Emotion"].value_counts().sort_index())

print("\nĐã lưu dữ liệu tại:", PROCESSED_DIR)
