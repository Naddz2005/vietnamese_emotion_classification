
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

CHECKPOINT_PATH = (
    BASE_DIR
    / "checkpoints"
    / "best_partial_finetune_weighted_phobert.pt"
)

RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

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

LABEL_NAMES = list(ID2LABEL.values())
LABEL_IDS = list(ID2LABEL.keys())


# ==========================================
# 2. LOAD MODEL
# ==========================================

def load_final_model():

    print("\n========== LOADING MODEL 4 ==========")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model = build_model(
        freeze_encoder=False,
        partial_finetune=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Model: Weighted Partial Fine-tuning PhoBERT")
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

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    print("Number of test samples:", len(all_labels))

    return all_labels, all_predictions


# ==========================================
# 4. EVALUATION METRICS
# ==========================================

def evaluate_model(y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision_macro = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print("\n========== MODEL 4 - TEST RESULTS ==========")

    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Macro Precision: {precision_macro:.4f}")
    print(f"Macro Recall   : {recall_macro:.4f}")
    print(f"Macro F1-score : {f1_macro:.4f}")
    print(f"Weighted F1    : {f1_weighted:.4f}")

    # Classification Report
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report_text)

    # Save Classification Report TXT
    report_txt_path = RESULT_DIR / "model4_classification_report.txt"

    with open(report_txt_path, "w", encoding="utf-8") as file:
        file.write("MODEL 4 - WEIGHTED PARTIAL FINE-TUNING PHOBERT\n\n")
        file.write(report_text)

    # Save Classification Report CSV
    report_df = pd.DataFrame(report_dict).transpose()

    report_csv_path = RESULT_DIR / "model4_classification_report.csv"

    report_df.to_csv(
        report_csv_path,
        encoding="utf-8-sig",
        float_format="%.4f"
    )

    # Save overall metrics
    metrics = {
        "Accuracy": accuracy,
        "Macro Precision": precision_macro,
        "Macro Recall": recall_macro,
        "Macro F1-score": f1_macro,
        "Weighted F1-score": f1_weighted
    }

    metrics_df = pd.DataFrame(
        list(metrics.items()),
        columns=["Metric", "Value"]
    )

    metrics_path = RESULT_DIR / "model4_test_metrics.csv"

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig",
        float_format="%.4f"
    )

    print("\nClassification Report saved:", report_txt_path)
    print("Classification Report CSV saved:", report_csv_path)
    print("Overall metrics saved:", metrics_path)

    return metrics


# ==========================================
# 5. CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABEL_IDS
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

    plt.title(
        "Confusion Matrix - Model 4 Weighted Partial Fine-tuning PhoBERT",
        fontsize=12
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()

    # Save Confusion Matrix PNG
    image_path = RESULT_DIR / "confusion_matrix_model4_test.png"

    plt.savefig(
        image_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    # Save Confusion Matrix CSV
    cm_df = pd.DataFrame(
        cm,
        index=LABEL_NAMES,
        columns=LABEL_NAMES
    )

    csv_path = RESULT_DIR / "model4_confusion_matrix.csv"

    cm_df.to_csv(
        csv_path,
        encoding="utf-8-sig"
    )

    print("\nConfusion Matrix image saved:", image_path)
    print("Confusion Matrix CSV saved:", csv_path)


# ==========================================
# 6. MAIN
# ==========================================

def main():

    print("\n==============================================")
    print("       MODEL 4 - FINAL TEST EVALUATION")
    print("       WEIGHTED PARTIAL FINE-TUNING PHOBERT")
    print("==============================================")

    print("Device:", DEVICE)

    # Load Test DataLoader
    _, _, test_loader = create_dataloaders(
        batch_size=2
    )

    # Load Model 4 checkpoint
    model = load_final_model()

    # Predict
    y_true, y_pred = predict(
        model,
        test_loader
    )

    # Evaluate
    evaluate_model(
        y_true,
        y_pred
    )

    # Confusion Matrix
    plot_confusion_matrix(
        y_true,
        y_pred
    )

    print("\n========== MODEL 4 EVALUATION COMPLETED ==========")

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
