
import torch
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from src.model import build_model
from src.dataset import create_dataloaders


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_frozen_phobert.pt"

BATCH_SIZE = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ID2LABEL = {
    0: "Anger",
    1: "Disgust",
    2: "Enjoyment",
    3: "Fear",
    4: "Other",
    5: "Sadness",
    6: "Surprise"
}

LABEL_NAMES = [
    ID2LABEL[i] for i in range(7)
]


# ==========================================
# 2. LOAD BEST MODEL
# ==========================================

def load_best_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print("Đang tải checkpoint tốt nhất...")

    model = build_model(freeze_encoder=True)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best Validation Macro F1:",
        checkpoint["best_val_macro_f1"]
    )

    print("Model device:", DEVICE)

    return model


# ==========================================
# 3. EVALUATE TEST DATASET
# ==========================================

def evaluate_test(model, test_loader):

    all_predictions = []
    all_labels = []

    print("\nĐang đánh giá trên tập Test...")

    with torch.inference_mode():

        for batch in test_loader:

            input_ids = batch["input_ids"].to(DEVICE)

            attention_mask = batch["attention_mask"].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    # ======================================
    # 4. CALCULATE METRICS
    # ======================================

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )
    )

    weighted_f1 = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )[2]

    # ======================================
    # 5. PRINT RESULTS
    # ======================================

    print("\n========== TEST RESULTS ==========")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro F1:  {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(7)),
            target_names=LABEL_NAMES,
            digits=4,
            zero_division=0
        )
    )

    # ======================================
    # 6. CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(7))
    )

    print("\n========== CONFUSION MATRIX ==========")

    print("Label order:", LABEL_NAMES)
    print(cm)

    print("\n========== EVALUATION COMPLETED ==========")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm
    }


# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("\n========== FROZEN PHOBERT EVALUATION ==========")

    print("Device:", DEVICE)

    # Chỉ lấy Test Loader
    _, _, test_loader = create_dataloaders(
        batch_size=BATCH_SIZE
    )

    print("Test samples:", len(test_loader.dataset))

    model = load_best_model()

    evaluate_test(model, test_loader)


if __name__ == "__main__":
    main()
