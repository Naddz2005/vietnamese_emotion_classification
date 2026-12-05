import py_vncorenlp
from pathlib import Path

MODEL_DIR = Path("models/vncorenlp").resolve()

print("Đang khởi tạo VnCoreNLP...")

rdrsegmenter = py_vncorenlp.VnCoreNLP(
    annotators=["wseg"],
    save_dir=str(MODEL_DIR)
)

print("Khởi tạo thành công!")

# Thử tách từ tiếng Việt
text = "Hôm nay tôi cảm thấy rất vui vì mọi thứ đều tuyệt vời!"

result = rdrsegmenter.word_segment(text)

print("\nVăn bản ban đầu:")
print(text)

print("\nKết quả sau khi tách từ:")
print(result)