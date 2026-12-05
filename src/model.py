
import torch
from transformers import AutoModelForSequenceClassification


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "vinai/phobert-base"
NUM_LABELS = 7
NUM_UNFROZEN_LAYERS = 2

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


# ==========================================
# 2. BUILD MODEL
# ==========================================

def build_model(
    freeze_encoder=True,
    partial_finetune=False
):

    print("Đang tải mô hình PhoBERT...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    # --------------------------------------
    # Model 1 và Model 2: Frozen Encoder
    # --------------------------------------

    if freeze_encoder:

        for param in model.roberta.parameters():
            param.requires_grad = False

        print("PhoBERT Encoder: FROZEN")
        print("Classification Head: TRAINABLE")

    # --------------------------------------
    # Model 3: Partial Fine-tuning
    # --------------------------------------

    elif partial_finetune:

        # Đóng băng toàn bộ Encoder trước
        for param in model.roberta.parameters():
            param.requires_grad = False

        # Mở khóa 2 Encoder layer cuối
        for layer in model.roberta.encoder.layer[-NUM_UNFROZEN_LAYERS:]:
            for param in layer.parameters():
                param.requires_grad = True

        print("PhoBERT Encoder: PARTIALLY TRAINABLE")
        print(f"Unfrozen layers: Last {NUM_UNFROZEN_LAYERS} layers")
        print("Classification Head: TRAINABLE")

    # --------------------------------------
    # Full Fine-tuning
    # --------------------------------------

    else:

        for param in model.parameters():
            param.requires_grad = True

        print("PhoBERT Encoder: TRAINABLE")
        print("Classification Head: TRAINABLE")

    # Lưu trạng thái
    model.encoder_frozen = freeze_encoder
    model.partial_finetune = partial_finetune

    print("Khởi tạo mô hình thành công!")

    return model


# ==========================================
# 3. SET TRAIN MODE
# ==========================================

def set_model_train_mode(model):

    model.train()

    # Model 1 và Model 2:
    # Giữ toàn bộ Encoder ở evaluation mode
    if model.encoder_frozen:
        model.roberta.eval()


# ==========================================
# 4. MODEL INFORMATION
# ==========================================

def get_model_info(model):

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_params = total_params - trainable_params

    print("\n========== MODEL INFORMATION ==========")

    print(f"Model name: {MODEL_NAME}")
    print(f"Architecture: {model.config.model_type}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(f"Number of labels: {model.config.num_labels}")

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {frozen_params:,}")

    print(f"Encoder frozen: {model.encoder_frozen}")
    print(f"Partial fine-tuning: {model.partial_finetune}")

    print("========================================\n")
