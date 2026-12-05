
import pandas as pd
from pathlib import Path

# Đường dẫn đến thư mục dữ liệu
DATA_DIR = Path("dataset/raw")

# Danh sách các tập dữ liệu
files = {
    "TRAIN": DATA_DIR / "train.csv",
    "VALIDATION": DATA_DIR / "validation.csv",
    "TEST": DATA_DIR / "test.csv"
}


def load_csv(file_path):
    """Đọc file CSV, hỗ trợ UTF-8 và UTF-8 BOM."""
    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {file_path}")

    return pd.read_csv(file_path, encoding="utf-8-sig")


def inspect_dataset(name, file_path):
    print("\n" + "=" * 60)
    print(f"KIỂM TRA TẬP DỮ LIỆU: {name}")
    print("=" * 60)

    df = load_csv(file_path)

    # 1. Kích thước dữ liệu
    print("\n1. KÍCH THƯỚC DỮ LIỆU")
    print(f"Số dòng: {df.shape[0]}")
    print(f"Số cột: {df.shape[1]}")

    # 2. Tên các cột
    print("\n2. TÊN CÁC CỘT")
    print(df.columns.tolist())

    # 3. Kiểu dữ liệu
    print("\n3. KIỂU DỮ LIỆU")
    print(df.dtypes)

    # 4. Hiển thị 5 dòng đầu
    print("\n4. NĂM DÒNG DỮ LIỆU ĐẦU TIÊN")
    print(df.head().to_string())

    # 5. Kiểm tra dữ liệu thiếu
    print("\n5. DỮ LIỆU BỊ THIẾU")
    print(df.isnull().sum())

    # 6. Kiểm tra dòng trùng lặp
    print("\n6. DỮ LIỆU TRÙNG LẶP")
    print(f"Số dòng trùng: {df.duplicated().sum()}")

    # 7. Thống kê tổng quan
    print("\n7. THỐNG KÊ TỔNG QUAN")
    print(df.info())

    return df


if __name__ == "__main__":

    datasets = {}

    for name, file_path in files.items():
        datasets[name] = inspect_dataset(name, file_path)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH KIỂM TRA CÁC TẬP DỮ LIỆU")
    print("=" * 60)
