
import torch
import pandas as pd

from pathlib import Path
from sklearn.metrics import classification_report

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
# 2. EVALUATE CHECKPOINT
# ==========================================

def evaluate_checkpoint(model_path, val_loader, model_type):

    print(f"\nĐang đánh giá: {model_path.name}")

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

    # Khởi tạo đúng cấu hình từng mô hình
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

    with torch.inference_mode():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = outputs.logits.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                batch["labels"].tolist()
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

    return report


# ==========================================
# 3. MAIN
# ==========================================

def main():

    print("\n========== MODEL COMPARISON ==========")

    print("Device:", DEVICE)

    _, val_loader, _ = create_dataloaders(
        batch_size=2
    )

    model1_path = CHECKPOINT_DIR / "best_frozen_phobert.pt"
    model2_path = CHECKPOINT_DIR / "best_weighted_frozen_phobert.pt"
    model3_path = CHECKPOINT_DIR / "best_partial_finetune_phobert.pt"

    # Đánh giá ba mô hình
    report1 = evaluate_checkpoint(
        model1_path, val_loader, "frozen"
    )

    report2 = evaluate_checkpoint(
        model2_path, val_loader, "frozen"
    )

    report3 = evaluate_checkpoint(
        model3_path, val_loader, "partial"
    )

    # --------------------------------------
    # PER-CLASS F1 COMPARISON
    # --------------------------------------

    results = []

    for label in LABEL_NAMES:

        results.append({
            "Emotion": label,
            "Model 1 F1": round(report1[label]["f1-score"], 4),
            "Model 2 F1": round(report2[label]["f1-score"], 4),
            "Model 3 F1": round(report3[label]["f1-score"], 4)
        })

    df = pd.DataFrame(results)

    print("\n========== PER-CLASS F1 COMPARISON ==========")
    print(df.to_string(index=False))

    # --------------------------------------
    # OVERALL COMPARISON
    # --------------------------------------

    print("\n========== OVERALL COMPARISON ==========")

    for name, report in [
        ("Model 1", report1),
        ("Model 2", report2),
        ("Model 3", report3)
    ]:

        print(
            f"{name}: "
            f"Accuracy = {report['accuracy']:.4f} | "
            f"Macro F1 = {report['macro avg']['f1-score']:.4f}"
        )


if __name__ == "__main__":
    main()
