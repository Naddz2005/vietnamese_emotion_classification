import py_vncorenlp
from pathlib import Path

MODEL_DIR = Path("models/vncorenlp")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Đang tải mô hình VnCoreNLP...")

py_vncorenlp.download_model(
    save_dir=str(MODEL_DIR.resolve())
)

print("TẢI VnCoreNLP THÀNH CÔNG!")