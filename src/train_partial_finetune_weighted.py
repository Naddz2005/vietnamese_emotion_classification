
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from transformers import get_linear_schedule_with_warmup

from src.model import (
    build_model,
    set_model_train_mode,
    get_model_info
)

from src.dataset import create_dataloaders


# ==========================================
# 1. CONFIGURATION
# ==========================================

EPOCHS = 5
BATCH_SIZE = 2

ENCODER_LEARNING_RATE = 2e-5
CLASSIFIER_LEARNING_RATE = 2e-4

WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

NUM_UNFROZEN_LAYERS = 2

BASE_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = (
    CHECKPOINT_DIR / "best_partial_finetune_weighted_phobert.pt"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. TRAIN ONE EPOCH
# ==========================================

def train_one_epoch(
    model,
    train_loader,
    optimizer,
    scheduler,
    criterion
):

    set_model_train_mode(model)

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for batch in train_loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        loss = criterion(
            outputs.logits,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            MAX_GRAD_NORM
        )

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

    avg_loss = total_loss / len(train_loader)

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

    return avg_loss, accuracy, macro_f1


# ==========================================
# 3. EVALUATE
# ==========================================

def evaluate(model, val_loader, criterion):

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.inference_mode():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(
                outputs.logits,
                labels
            )

            total_loss += loss.item()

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

    avg_loss = total_loss / len(val_loader)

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

    return avg_loss, accuracy, macro_f1


# ==========================================
# 4. MAIN TRAINING PIPELINE
# ==========================================

def train():

    print("\n========== PARTIAL FINE-TUNING TRAINING ==========")

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------
    # Tạo DataLoader
    # --------------------------------------

    train_loader, val_loader, _ = create_dataloaders(
        batch_size=BATCH_SIZE
    )

    print("\nTrain samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Batch size:", BATCH_SIZE)

    # --------------------------------------
    # Khởi tạo Class Weights
    # --------------------------------------

    class_weights = torch.tensor(
        [
            2.0248,  # Anger
            0.7406,  # Disgust
            0.5082,  # Enjoyment
            2.5054,  # Fear
            0.7762,  # Other
            0.8360,  # Sadness
            3.2851   # Surprise
        ],
        dtype=torch.float32
    ).to(DEVICE)

    print("\n========== CLASS WEIGHTS ==========")

    for label, weight in zip(
        ["Anger", "Disgust", "Enjoyment", "Fear",
        "Other", "Sadness", "Surprise"],
        class_weights
    ):
        print(f"{label}: {weight.item():.4f}")

    # --------------------------------------
    # Weighted CrossEntropyLoss
    # --------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------
    # Khởi tạo Partial Fine-tuning Model
    # --------------------------------------

    model = build_model(
        freeze_encoder=False,
        partial_finetune=True
    )

    model.to(DEVICE)

    get_model_info(model)

    # --------------------------------------
    # Tách tham số Encoder và Classifier
    # --------------------------------------

    encoder_parameters = []
    classifier_parameters = []

    for name, param in model.named_parameters():

        if not param.requires_grad:
            continue

        if name.startswith("roberta."):
            encoder_parameters.append(param)

        else:
            classifier_parameters.append(param)

    print("\n========== OPTIMIZER CONFIGURATION ==========")

    print(
        "Trainable Encoder parameters:",
        sum(p.numel() for p in encoder_parameters)
    )

    print(
        "Trainable Classifier parameters:",
        sum(p.numel() for p in classifier_parameters)
    )

    # --------------------------------------
    # AdamW với hai Learning Rate
    # --------------------------------------

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": ENCODER_LEARNING_RATE
            },
            {
                "params": classifier_parameters,
                "lr": CLASSIFIER_LEARNING_RATE
            }
        ],
        weight_decay=WEIGHT_DECAY
    )

    print("Encoder LR:", ENCODER_LEARNING_RATE)
    print("Classifier LR:", CLASSIFIER_LEARNING_RATE)

    # --------------------------------------
    # Learning Rate Scheduler
    # --------------------------------------

    total_steps = len(train_loader) * EPOCHS

    warmup_steps = int(total_steps * 0.1)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # --------------------------------------
    # Training
    # --------------------------------------

    best_f1 = -1.0
    history = []

    for epoch in range(EPOCHS):

        print(
            f"\n========== EPOCH {epoch + 1}/{EPOCHS} =========="
        )

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion
        )

        val_loss, val_acc, val_f1 = evaluate(
            model,
            val_loader,
            criterion
        )

        print("\nTRAIN RESULTS")
        print(f"Loss: {train_loss:.4f}")
        print(f"Accuracy: {train_acc:.4f}")
        print(f"Macro F1: {train_f1:.4f}")

        print("\nVALIDATION RESULTS")
        print(f"Loss: {val_loss:.4f}")
        print(f"Accuracy: {val_acc:.4f}")
        print(f"Macro F1: {val_f1:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1
        })

        # ----------------------------------
        # Lưu checkpoint tốt nhất
        # ----------------------------------

        if val_f1 > best_f1:

            best_f1 = val_f1

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "best_val_macro_f1": best_f1,
                    "model_name": "vinai/phobert-base",
                    "num_labels": 7,
                    "unfrozen_layers": NUM_UNFROZEN_LAYERS,
                    "encoder_learning_rate": ENCODER_LEARNING_RATE,
                    "classifier_learning_rate": CLASSIFIER_LEARNING_RATE
                },
                BEST_MODEL_PATH
            )

            print("\nSaved best model:", BEST_MODEL_PATH)

        if DEVICE.type == "cuda":

            print(
                "GPU memory allocated:",
                round(
                    torch.cuda.memory_allocated() / 1024**2,
                    2
                ),
                "MB"
            )

    print("\n========== TRAINING COMPLETED ==========")

    print(f"Best Validation Macro F1: {best_f1:.4f}")

    print("Best model:", BEST_MODEL_PATH)

    return history


if __name__ == "__main__":
    train()
