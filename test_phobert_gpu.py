
import torch

from src.model import build_model
from src.dataset import create_dataloaders


def test_phobert_gpu():

    print("\n========== PHOBERT GPU TEST ==========\n")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng!")

    device = torch.device("cuda:0")

    # 1. Thông tin GPU
    print("GPU:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print(f"Total GPU memory: {properties.total_memory / 1024**3:.2f} GB")

    # 2. Tạo DataLoader
    print("\nĐang tạo DataLoader...")

    train_loader, _, _ = create_dataloaders()

    batch = next(iter(train_loader))

    # Chỉ lấy 1 mẫu để kiểm tra GPU
    input_ids = batch["input_ids"][:1].to(device)
    attention_mask = batch["attention_mask"][:1].to(device)

    # 3. Khởi tạo mô hình
    print("\nĐang khởi tạo PhoBERT...")

    model = build_model()
    model.to(device)
    model.eval()

    print("Model device:", next(model.parameters()).device)

    # 4. Forward Pass trên GPU
    print("\nĐang thực hiện Forward Pass...")

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)

    # Đồng bộ GPU trước khi đo
    torch.cuda.synchronize()

    print("\n========== RESULTS ==========")

    print("Input shape:", input_ids.shape)
    print("Logits shape:", logits.shape)
    print("Probabilities:", probabilities.cpu())

    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**2, 2),
        "MB"
    )

    print(
        "GPU memory reserved:",
        round(torch.cuda.memory_reserved() / 1024**2, 2),
        "MB"
    )

    assert logits.shape == (1, 7)
    assert torch.isfinite(logits).all()

    print("\nPHOBERT GPU TEST: PASSED")


if __name__ == "__main__":
    test_phobert_gpu()
