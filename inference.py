
import torch
from pathlib import Path
from transformers import AutoTokenizer

from src.model import build_model, ID2LABEL
import py_vncorenlp

import streamlit as st
# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "vncorenlp"
MODEL_PATH = (
    BASE_DIR
    / "checkpoints"
    / "best_partial_finetune_weighted_phobert.pt"
)

MODEL_NAME = "vinai/phobert-base"

MAX_LENGTH = 192

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. LOAD MODEL AND TOKENIZER
# ==========================================

def load_model():

    print("Đang tải PhoBERT Tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=False
    )

    print("Đang khởi tạo VnCoreNLP...")

    global segmenter
    segmenter = py_vncorenlp.VnCoreNLP(
        annotators=["wseg"],
        save_dir=str(MODEL_DIR.resolve())
    )
    
    print("Đang khởi tạo Model 4...")

    model = build_model(
        freeze_encoder=False,
        partial_finetune=True
    )

    print("Đang tải checkpoint...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print(f"Đã tải mô hình thành công!")
    print(f"Best Epoch: {checkpoint['epoch']}")
    print(f"Best Validation Macro F1: "
          f"{checkpoint['best_val_macro_f1']:.4f}")
    print(f"Device: {DEVICE}")

    return model, tokenizer, segmenter


# ==========================================
# 3. INITIALIZE MODEL
# ==========================================

@st.cache_resource
def get_inference_components():
    return load_model()


model, tokenizer, segmenter = get_inference_components()


# ==========================================
# 4. TEXT PREPROCESSING
# ==========================================

def preprocess_text(text):

    if not isinstance(text, str):
        text = str(text)

    # Tách từ tiếng Việt bằng VnCoreNLP
    segmented = segmenter.word_segment(text)

    segmented_text = " ".join(segmented)

    # Tokenize bằng PhoBERT
    encoding = tokenizer(
        segmented_text,
        add_special_tokens=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="pt"
    )

    return {
        "input_ids": encoding["input_ids"].to(DEVICE),
        "attention_mask": encoding["attention_mask"].to(DEVICE)
    }


# ==========================================
# 5. EMOTION PREDICTION
# ==========================================


import re

def validate_input(text):
    """
    Kiểm tra tính hợp lệ cơ bản của bình luận.
    """

    if not isinstance(text, str) or not text.strip():
        return False, "Vui lòng nhập nội dung bình luận!"

    # Kiểm tra có ít nhất một chữ cái tiếng Việt hoặc tiếng Anh
    if not re.search(r"[a-zA-ZÀ-ỹ]", text):
        return False, "Bình luận cần chứa chữ cái hoặc từ ngữ hợp lệ!"

    # Kiểm tra nội dung có phải chuỗi ký tự lặp vô nghĩa đơn giản
    normalized = re.sub(r"\s+", "", text).lower()

    if len(normalized) >= 5 and len(set(normalized)) == 1:
        return False, "Bình luận không có đủ nội dung để phân loại!"

    return True, ""



def predict_emotion(text):

    # Kiểm tra đầu vào
    is_valid, message = validate_input(text)

    if not is_valid:
        raise ValueError(message)

    # Tiền xử lý
    inputs = preprocess_text(text)

    # Dự đoán
    with torch.no_grad():

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        logits = outputs.logits

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predicted_id = torch.argmax(
            probabilities,
            dim=1
        ).item()

    # Lấy nhãn dự đoán
    predicted_label = ID2LABEL[predicted_id]

    # Lấy xác suất từng lớp
    class_probabilities = {
        ID2LABEL[i]: round(
            probabilities[0][i].item() * 100,
            2
        )
        for i in range(len(ID2LABEL))
    }

    return {
        "predicted_label": predicted_label,
        "confidence": class_probabilities[predicted_label],
        "probabilities": class_probabilities
    }


if __name__ == "__main__":

    print("\n========== KIỂM THỬ PHÂN LOẠI ==========")

    while True:

        text = input("\nNhập bình luận (gõ 'exit' để thoát): ")

        if text.strip().lower() == "exit":
            break

        try:
            result = predict_emotion(text)

            print("\nKẾT QUẢ DỰ ĐOÁN")
            print("------------------------------")

            print(
                f"Cảm xúc: {result['predicted_label']}"
            )

            print(
                f"Độ tin cậy: {result['confidence']}%"
            )

            print("\nXác suất từng lớp:")

            for label, probability in result["probabilities"].items():

                print(f"{label}: {probability}%")

        except Exception as e:
            print(f"Lỗi: {e}")