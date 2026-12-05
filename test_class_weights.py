
import torch

from src.dataset import create_dataloaders
from src.train import calculate_class_weights, DEVICE


def main():

    print("========== TEST CLASS WEIGHTS ==========")

    train_loader, _, _ = create_dataloaders(
        batch_size=2
    )

    weights = calculate_class_weights(train_loader)

    print("\nClass weights:", weights)
    print("Device:", weights.device)

    assert len(weights) == 7
    assert torch.all(weights > 0)
    assert torch.isfinite(weights).all()

    print("\nCLASS WEIGHTS TEST: PASSED")


if __name__ == "__main__":
    main()
