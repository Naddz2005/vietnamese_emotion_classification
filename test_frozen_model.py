
import torch

from src.model import build_model, get_model_info


def test_frozen_model():

    print("\n========== TEST FROZEN PHOBERT ==========\n")

    # 1. Khởi tạo mô hình Frozen
    model = build_model(freeze_encoder=True)

    # 2. Thống kê tham số
    get_model_info(model)

    # 3. Kiểm tra trạng thái Encoder
    encoder_frozen = all(
        not p.requires_grad
        for p in model.roberta.parameters()
    )

    classifier_trainable = all(
        p.requires_grad
        for p in model.classifier.parameters()
    )

    print("Encoder frozen:", encoder_frozen)
    print("Classifier trainable:", classifier_trainable)

    assert encoder_frozen
    assert classifier_trainable

    # 4. Chuyển mô hình sang GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)

    print("Device:", device)

    # 5. Kiểm tra Forward Pass
    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (1, 192)
    ).to(device)

    attention_mask = torch.ones(
        (1, 192),
        dtype=torch.long
    ).to(device)

    model.eval()

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    print("Logits shape:", outputs.logits.shape)

    assert outputs.logits.shape == (1, 7)

    # 6. Kiểm tra Backward Pass
    model.train()

    if model.encoder_frozen:
        model.roberta.eval()

    model.zero_grad(set_to_none=True)

    sample_labels = torch.tensor(
        [2],
        dtype=torch.long,
        device=device
    )

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=sample_labels
    )

    outputs.loss.backward()

    # Encoder không được có gradient
    encoder_has_grad = any(
        p.grad is not None
        for p in model.roberta.parameters()
    )

    # Classification Head phải có gradient
    classifier_has_grad = all(
        p.grad is not None
        for p in model.classifier.parameters()
    )

    print("Encoder has gradient:", encoder_has_grad)
    print("Classifier has gradient:", classifier_has_grad)

    assert not encoder_has_grad
    assert classifier_has_grad

    print("\nFROZEN PHOBERT TEST: PASSED")


if __name__ == "__main__":
    test_frozen_model()
