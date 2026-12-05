
import torch
from transformers import AutoModelForSequenceClassification

# ==============================
# MODEL CONFIGURATION
# ==============================

MODEL_NAME = "vinai/phobert-base"
NUM_LABELS = 7

ID2LABEL = {
    0: "Anger",
    1: "Disgust",
    2: "Enjoyment",
    3: "Fear",
    4: "Other",
    5: "Sadness",
    6: "Surprise"
}

LABEL2ID = {
    label: idx for idx, label in ID2LABEL.items()
}


# ==============================
# BUILD MODEL
# ==============================

def build_model():
    """
    Khởi tạo PhoBERT-base cho bài toán
    phân loại cảm xúc với 7 nhãn.
    """

    print("Đang tải mô hình PhoBERT...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    print("Khởi tạo mô hình thành công!")

    return model


# ==============================
# MODEL INFORMATION
# ==============================

def get_model_info(model):

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n========== MODEL INFORMATION ==========")
    print(f"Model name: {MODEL_NAME}")
    print(f"Architecture: {model.config.model_type}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(f"Number of labels: {model.config.num_labels}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("========================================\n")
