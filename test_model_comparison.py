
import torch
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from src.model import build_model
from src.dataset import create_dataloaders


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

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


# ==========================================
# 2. EVALUATE ONE CHECKPOINT
# ==========================================

def evaluate_checkpoint(
    model_path,
    val_loader,
    model_type
):

    print(f"\nĐang đánh giá: {model_path.name}")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

    # Khởi tạo đúng cấu hình mô hình
    if model_type == "partial":

        model = build_model(
            freeze_encoder=False,
            partial_finetune=True
        )

    else:

        model = build_model(
            freeze_encoder=True
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    all_predictions = []
    all_labels = []

    # --------------------------------------
    # Inference trên Validation
    # --------------------------------------

    with torch.inference_mode():

        for batch in val_loader:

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
                labels.tolist()
            )

    # --------------------------------------
    # Tính Metrics
    # --------------------------------------

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(7)),
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0
    )

    del model

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "report": report
    }


# ==========================================
# 3. MAIN COMPARISON
# ==========================================

def main():

    print("\n========== FOUR MODEL COMPARISON ==========")

    print("Device:", DEVICE)

    # --------------------------------------
    # Tạo Validation DataLoader
    # --------------------------------------

    _, val_loader, _ = create_dataloaders(
        batch_size=2
    )

    print("\nValidation samples:", len(val_loader.dataset))

    # --------------------------------------
    # Khai báo 4 Checkpoints
    # --------------------------------------

    models = [
        {
            "name": "Model 1 - Frozen",
            "path": CHECKPOINT_DIR / "best_frozen_phobert.pt",
            "type": "frozen"
        },
        {
            "name": "Model 2 - Weighted Frozen",
            "path": CHECKPOINT_DIR / "best_weighted_frozen_phobert.pt",
            "type": "frozen"
        },
        {
            "name": "Model 3 - Partial Fine-tuning",
            "path": CHECKPOINT_DIR / "best_partial_finetune_phobert.pt",
            "type": "partial"
        },
        {
            "name": "Model 4 - Weighted Partial",
            "path": CHECKPOINT_DIR / "best_partial_finetune_weighted_phobert.pt",
            "type": "partial"
        }
    ]

    results = {}

    # --------------------------------------
    # Đánh giá lần lượt 4 mô hình
    # --------------------------------------

    for model_info in models:

        result = evaluate_checkpoint(
            model_info["path"],
            val_loader,
            model_info["type"]
        )

        results[model_info["name"]] = result

        print("\nRESULT:")
        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Macro F1: {result['macro_f1']:.4f}")

    # ======================================
    # 4. OVERALL COMPARISON
    # ======================================

    print("\n========== OVERALL COMPARISON ==========")

    overall_results = []

    for model_name, result in results.items():

        overall_results.append({
            "Model": model_name,
            "Accuracy": round(result["accuracy"], 4),
            "Macro F1": round(result["macro_f1"], 4)
        })

    overall_df = pd.DataFrame(overall_results)

    print(
        overall_df.to_string(index=False)
    )

    # ======================================
    # 5. PER-CLASS F1 COMPARISON
    # ======================================

    print("\n========== PER-CLASS F1 COMPARISON ==========")

    class_results = []

    for label in LABEL_NAMES:

        row = {
            "Emotion": label
        }

        for model_name, result in results.items():

            row[model_name] = round(
                result["report"][label]["f1-score"],
                4
            )

        class_results.append(row)

    class_df = pd.DataFrame(class_results)

    print(
        class_df.to_string(index=False)
    )

    # ======================================
    # 6. SAVE RESULTS
    # ======================================

    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)

    overall_df.to_csv(
        results_dir / "four_model_overall_comparison.csv",
        index=False
    )

    class_df.to_csv(
        results_dir / "four_model_per_class_f1.csv",
        index=False
    )

    print("\nComparison results saved successfully!")

    print("\n========== COMPARISON COMPLETED ==========")


if __name__ == "__main__":
    main()
