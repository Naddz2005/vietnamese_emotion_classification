
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Đường dẫn dữ liệu
DATA_DIR = Path("dataset/raw")

files = {
    "Train": DATA_DIR / "train.csv",
    "Validation": DATA_DIR / "validation.csv",
    "Test": DATA_DIR / "test.csv"
}

# Đọc dữ liệu
datasets = {
    name: pd.read_csv(path, encoding="utf-8-sig")
    for name, path in files.items()
}

# Gộp dữ liệu để phân tích tổng quan
all_data = pd.concat(datasets.values(), ignore_index=True)

# 1. Thống kê số lượng từng nhãn
print("=" * 60)
print("1. PHÂN BỐ CẢM XÚC TRÊN TOÀN BỘ DỮ LIỆU")
print("=" * 60)

emotion_counts = all_data["Emotion"].value_counts()

emotion_summary = pd.DataFrame({
    "Số lượng": emotion_counts,
    "Tỷ lệ (%)": (emotion_counts / len(all_data) * 100).round(2)
})

print(emotion_summary)

# 2. Thống kê từng tập dữ liệu
print("\n" + "=" * 60)
print("2. PHÂN BỐ CẢM XÚC THEO TỪNG TẬP")
print("=" * 60)

for name, df in datasets.items():
    print(f"\n{name}:")
    print(df["Emotion"].value_counts().sort_index())

# 3. Kiểm tra nhãn không hợp lệ
expected_labels = {
    "Enjoyment", "Sadness", "Anger",
    "Fear", "Disgust", "Surprise", "Other"
}

actual_labels = set(all_data["Emotion"].unique())

print("\n" + "=" * 60)
print("3. KIỂM TRA NHÃN")
print("=" * 60)
print("Các nhãn hiện có:", sorted(actual_labels))
print("Nhãn không hợp lệ:", actual_labels - expected_labels)
print("Nhãn còn thiếu:", expected_labels - actual_labels)

# 4. Kiểm tra trùng lặp giữa các tập
print("\n" + "=" * 60)
print("4. KIỂM TRA TRÙNG LẶP GIỮA CÁC TẬP")
print("=" * 60)

for name, df in datasets.items():
    print(f"{name}: {df['Sentence'].duplicated().sum()} câu trùng trong tập")

split_names = list(datasets.keys())

for i in range(len(split_names)):
    for j in range(i + 1, len(split_names)):
        name_a = split_names[i]
        name_b = split_names[j]

        sentences_a = set(datasets[name_a]["Sentence"])
        sentences_b = set(datasets[name_b]["Sentence"])

        overlap = sentences_a.intersection(sentences_b)

        print(f"{name_a} - {name_b}: {len(overlap)} câu trùng")

# 5. Vẽ biểu đồ phân bố cảm xúc
plt.figure(figsize=(10, 6))

sns.countplot(
    data=all_data,
    x="Emotion",
    order=sorted(expected_labels),
    hue="Emotion",
    palette="Set2",
    legend=False
)

plt.title("Phân bố 7 lớp cảm xúc trong UIT-VSMEC")
plt.xlabel("Emotion")
plt.ylabel("Number of comments")
plt.xticks(rotation=30)
plt.tight_layout()

# Lưu biểu đồ
Path("results").mkdir(exist_ok=True)
plt.savefig("results/emotion_distribution.png", dpi=300)

plt.show()

# 6. Vẽ biểu đồ tỷ lệ phần trăm
plt.figure(figsize=(10, 6))

sns.barplot(
    x=emotion_summary.index,
    y=emotion_summary["Tỷ lệ (%)"],
    hue=emotion_summary.index,
    palette="Set2",
    legend=False
)

plt.title("Tỷ lệ các lớp cảm xúc trong UIT-VSMEC")
plt.xlabel("Emotion")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig("results/emotion_percentage.png", dpi=300)
plt.show()


print("\n" + "=" * 60)
print("5. CHI TIẾT CÁC CÂU BỊ TRÙNG LẶP")
print("=" * 60)

# Kiểm tra câu trùng trong từng tập
for name, df in datasets.items():
    duplicated_rows = df[
        df["Sentence"].duplicated(keep=False)
    ].sort_values("Sentence")

    print(f"\n{name}:")
    if duplicated_rows.empty:
        print("Không có câu trùng.")
    else:
        print(duplicated_rows[
            ["Emotion", "Sentence"]
        ].to_string(index=False))

# Kiểm tra câu trùng giữa Train và Validation
train_val_overlap = set(datasets["Train"]["Sentence"]) & set(
    datasets["Validation"]["Sentence"]
)

print("\nCác câu trùng giữa Train và Validation:")

for sentence in sorted(train_val_overlap):
    print(f"\nCâu: {sentence}")

    print("Trong Train:")
    print(
        datasets["Train"].loc[
            datasets["Train"]["Sentence"] == sentence,
            ["Emotion", "Sentence"]
        ].to_string(index=False)
    )

    print("Trong Validation:")
    print(
        datasets["Validation"].loc[
            datasets["Validation"]["Sentence"] == sentence,
            ["Emotion", "Sentence"]
        ].to_string(index=False)
    )


print("\nHOÀN THÀNH PHÂN TÍCH DỮ LIỆU!")
