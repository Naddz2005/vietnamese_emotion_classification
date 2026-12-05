
import torch

from src.dataset import create_dataloaders
from src.model import build_model


def test_dataloader_model():

    print("\n========== TEST DATALOADER + PHOBERT ==========\n")

    # ==========================================
    # 1. TẠO DATALOADER
    # ==========================================

    print("Đang tạo DataLoader...")

    train_loader, val_loader, test_loader = create_dataloaders()

    print("Tạo DataLoader thành công!")

    print("\n========== DATASET INFORMATION ==========")

    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # ==========================================
    # 2. LẤY MỘT BATCH THỰC TẾ
    # ==========================================

    print("\nĐang lấy batch dữ liệu Train...")

    batch = next(iter(train_loader))

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]

    print("\n========== BATCH INFORMATION ==========")

    print("Input IDs shape:", input_ids.shape)
    print("Attention Mask shape:", attention_mask.shape)
    print("Labels shape:", labels.shape)

    print("\nInput IDs dtype:", input_ids.dtype)
    print("Attention Mask dtype:", attention_mask.dtype)
    print("Labels dtype:", labels.dtype)

    print("\nLabels:", labels.tolist())

    # ==========================================
    # 3. KIỂM TRA DỮ LIỆU
    # ==========================================

    assert input_ids.shape == (16, 192)
    assert attention_mask.shape == (16, 192)
    assert labels.shape == (16,)

    assert input_ids.dtype == torch.long
    assert attention_mask.dtype == torch.long
    assert labels.dtype == torch.long

    assert torch.all((labels >= 0) & (labels < 7))

    print("\nDATASET VALIDATION: PASSED")

    # ==========================================
    # 4. KHỞI TẠO PHOBERT
    # ==========================================

    print("\nĐang khởi tạo PhoBERT...")

    model = build_model()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    print("Device:", device)

    # ==========================================
    # 5. ĐƯA BATCH VÀO PHOBERT
    # ==========================================

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    labels = labels.to(device)

    print("\nĐang thực hiện Forward Pass...")

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

    logits = outputs.logits
    loss = outputs.loss

    # ==========================================
    # 6. KIỂM TRA KẾT QUẢ
    # ==========================================

    print("\n========== PHOBERT OUTPUT ==========")

    print("Logits shape:", logits.shape)
    print("Loss:", loss.item())

    probabilities = torch.softmax(logits, dim=-1)

    predictions = torch.argmax(logits, dim=-1)

    print("\nPredicted labels:", predictions.tolist())
    print("Actual labels:", labels.tolist())

    print("\nProbability sum:", probabilities.sum(dim=1))

    # ==========================================
    # 7. ASSERTIONS
    # ==========================================

    assert logits.shape == (16, 7)
    assert torch.isfinite(loss)
    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(16, device=device),
        atol=1e-5
    )

    print("\n========================================")
    print("DATALOADER + PHOBERT TEST: PASSED")
    print("========================================")


if __name__ == "__main__":
    test_dataloader_model()
