
import torch

from src.dataset import create_dataloaders


print("Đang tạo DataLoader...")

train_loader, val_loader, test_loader = create_dataloaders()

print("\n========== THỐNG KÊ DATASET ==========")

print("Train:", len(train_loader.dataset))
print("Validation:", len(val_loader.dataset))
print("Test:", len(test_loader.dataset))

print("\n========== KIỂM TRA MỘT BATCH ==========")

batch = next(iter(train_loader))

print("Input IDs shape:", batch["input_ids"].shape)
print("Attention Mask shape:", batch["attention_mask"].shape)
print("Labels shape:", batch["labels"].shape)

print("\nInput IDs:", batch["input_ids"][0])
print("Attention Mask:", batch["attention_mask"][0])
print("Label:", batch["labels"][0].item())

print("\nKiểu dữ liệu:")
print("Input IDs:", batch["input_ids"].dtype)
print("Attention Mask:", batch["attention_mask"].dtype)
print("Labels:", batch["labels"].dtype)

assert batch["input_ids"].shape == (16, 192)
assert batch["attention_mask"].shape == (16, 192)
assert batch["labels"].shape == (16,)

print("\nDATASET VÀ DATALOADER HOẠT ĐỘNG THÀNH CÔNG!")
