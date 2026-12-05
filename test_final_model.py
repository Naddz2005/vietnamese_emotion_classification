
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.model import build_model
from src.dataset import create_dataloaders


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_partial_finetune_phobert.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ID2LABEL = {
    0: "Anger",
    1: "Disgust",
    2: "Enjoyment",
    3: "Fear",
    4: "Other",
    5: "Sadness",
    6: "Surprise"
}

LABEL_NAMES = list(ID2LABEL.values())


# ==========================================
# 2. LOAD MODEL
# ==========================================

def load_final_model():

    print("\n========== LOADING FINAL MODEL ==========")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model = build_model(
        freeze_encoder=False,
        partial_finetune=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH.name)
    print("Device:", DEVICE)
    print("Model loaded successfully!")

    return model


# ==========================================
# 3. PREDICTION
# ==========================================

def predict(model, test_loader):

    all_predictions = []
    all_labels = []

    print("\n========== RUNNING TEST EVALUATION ==========")

    with torch.inference_mode():

        for batch in test_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            labels = batch["labels"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = outputs.logits.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    return all_labels, all_predictions


# ==========================================
# 4. EVALUATION METRICS
# ==========================================

def evaluate_model(y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision_macro = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Macro Precision: {precision_macro:.4f}")
    print(f"Macro Recall   : {recall_macro:.4f}")
    print(f"Macro F1-score : {f1_macro:.4f}")
    print(f"Weighted F1    : {f1_weighted:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(7)),
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0
    )

    print(report)

    return accuracy, precision_macro, recall_macro, f1_macro, f1_weighted


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(7))
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES
    )

    plt.title("Confusion Matrix - Partial Fine-tuning PhoBERT")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()

    output_path = BASE_DIR / "results"
    output_path.mkdir(exist_ok=True)

    plt.savefig(
        output_path / "confusion_matrix_final.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nConfusion matrix saved successfully!")


# ==========================================
# 6. MAIN
# ==========================================

def main():

    print("\n==========================================")
    print("       FINAL MODEL EVALUATION")
    print("==========================================")

    print("Device:", DEVICE)

    # Load Test DataLoader
    _, _, test_loader = create_dataloaders(batch_size=2)

    # Load best checkpoint
    model = load_final_model()

    # Predict
    y_true, y_pred = predict(model, test_loader)

    # Evaluate
    evaluate_model(y_true, y_pred)

    # Confusion Matrix
    plot_confusion_matrix(y_true, y_pred)

    print("\n========== EVALUATION COMPLETED ==========")

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
