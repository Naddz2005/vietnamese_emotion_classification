
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_DIR = Path("dataset/processed")
RESULT_DIR = Path("results")

RESULT_DIR.mkdir(exist_ok=True)

files = {
    "Train": DATA_DIR / "train.csv",
    "Validation": DATA_DIR / "validation.csv",
    "Test": DATA_DIR / "test.csv"
}

# 1. Đọc dữ liệu
datasets = {
    name: pd.read_csv(path, encoding="utf-8-sig")
    for name, path in files.items()
}

all_data = pd.concat(
    datasets.values(),
    ignore_index=True
)

# 2. Tính độ dài văn bản
all_data["char_length"] = all_data["Sentence"].astype(str).str.len()

all_data["word_count"] = (
    all_data["Sentence"].astype(str).str.split().str.len()
)

print("=" * 60)
print("1. THỐNG KÊ ĐỘ DÀI BÌNH LUẬN")
print("=" * 60)

print(
    all_data[["char_length", "word_count"]]
    .describe()
    .round(2)
)

# 3. Thống kê độ dài theo từng lớp cảm xúc
print("\n" + "=" * 60)
print("2. ĐỘ DÀI BÌNH LUẬN THEO CẢM XÚC")
print("=" * 60)

emotion_stats = all_data.groupby("Emotion").agg(
    So_luong=("Sentence", "count"),
    Ky_tu_trung_binh=("char_length", "mean"),
    Tu_trung_binh=("word_count", "mean"),
    Tu_ngan_nhat=("word_count", "min"),
    Tu_dai_nhat=("word_count", "max")
).round(2)

print(emotion_stats)

# 4. Phân tích độ dài trên từng tập
print("\n" + "=" * 60)
print("3. ĐỘ DÀI BÌNH LUẬN THEO TỪNG TẬP")
print("=" * 60)

for name, df in datasets.items():
    df["char_length"] = df["Sentence"].astype(str).str.len()
    df["word_count"] = (
        df["Sentence"].astype(str).str.split().str.len()
    )

    print(f"\n{name}:")
    print(
        df[["char_length", "word_count"]]
        .describe()
        .round(2)
    )

# 5. Biểu đồ phân bố số từ
plt.figure(figsize=(10, 6))

sns.histplot(
    data=all_data,
    x="word_count",
    bins=40,
    kde=True
)

plt.title("Phân bố số lượng từ trong bình luận")
plt.xlabel("Số từ")
plt.ylabel("Số lượng bình luận")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "word_count_distribution.png",
    dpi=300
)

plt.show()

# 6. Biểu đồ phân bố số ký tự
plt.figure(figsize=(10, 6))

sns.histplot(
    data=all_data,
    x="char_length",
    bins=40,
    kde=True
)

plt.title("Phân bố số ký tự trong bình luận")
plt.xlabel("Số ký tự")
plt.ylabel("Số lượng bình luận")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "char_length_distribution.png",
    dpi=300
)

plt.show()

# 7. So sánh số từ giữa các lớp cảm xúc
plt.figure(figsize=(11, 6))

sns.boxplot(
    data=all_data,
    x="Emotion",
    y="word_count",
    hue="Emotion",
    palette="Set2",
    legend=False
)

plt.title("Độ dài bình luận theo lớp cảm xúc")
plt.xlabel("Emotion")
plt.ylabel("Số từ")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "word_count_by_emotion.png",
    dpi=300
)

plt.show()

print("\nHOÀN THÀNH PHÂN TÍCH ĐỘ DÀI VĂN BẢN!")
