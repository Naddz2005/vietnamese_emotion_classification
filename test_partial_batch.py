
import torch
import torch.nn as nn

from src.model import build_model
from src.dataset import create_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)

train_loader, _, _ = create_dataloaders(batch_size=2)

model = build_model(
    freeze_encoder=False,
    partial_finetune=True
)

model.to(DEVICE)
model.train()

# Optimizer chỉ cập nhật tham số được mở khóa
optimizer = torch.optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=2e-5
)

criterion = nn.CrossEntropyLoss()

print("\n========== TEST ONE TRAINING BATCH ==========")

try:
    batch = next(iter(train_loader))

    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)
    labels = batch["labels"].to(DEVICE)

    optimizer.zero_grad(set_to_none=True)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    )

    loss = criterion(outputs.logits, labels)

    loss.backward()

    optimizer.step()

    print("Forward pass: SUCCESS")
    print("Backward pass: SUCCESS")
    print("Optimizer step: SUCCESS")
    print("Loss:", round(loss.item(), 4))

    if DEVICE.type == "cuda":
        print(
            "GPU memory allocated:",
            round(torch.cuda.memory_allocated() / 1024**2, 2),
            "MB"
        )

    print("\nTEST PASSED!")

except RuntimeError as e:
    print("\nTEST FAILED!")
    print(e)

finally:
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
