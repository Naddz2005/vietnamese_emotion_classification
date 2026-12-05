
import torch
from src.model import build_model, get_model_info

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n========== TEST PARTIAL FINE-TUNING ==========")

model = build_model(
    freeze_encoder=False,
    partial_finetune=True
)

model.to(DEVICE)

get_model_info(model)

print("\n========== ENCODER LAYER STATUS ==========")

for i, layer in enumerate(model.roberta.encoder.layer):

    trainable = any(
        param.requires_grad
        for param in layer.parameters()
    )

    print(
        f"Layer {i}:",
        "TRAINABLE" if trainable else "FROZEN"
    )

print("\n========== CLASSIFICATION HEAD STATUS ==========")

for name, param in model.classifier.named_parameters():
    print(name, "TRAINABLE" if param.requires_grad else "FROZEN")

print("\nDevice:", DEVICE)
print("TEST COMPLETED!")
