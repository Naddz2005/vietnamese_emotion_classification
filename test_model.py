
import torch
from src.model import build_model, get_model_info

def test_model():

    print("========== TEST MODEL INITIALIZATION ==========")

    # 1. Khởi tạo mô hình
    model = build_model()

    # 2. Thống kê mô hình
    get_model_info(model)

    # 3. Chọn thiết bị
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    model.to(device)
    model.eval()

    # 4. Tạo dữ liệu đầu vào giả lập
    batch_size = 2
    sequence_length = 192

    input_ids = torch.randint(
        0,
        model.config.vocab_size,
        (batch_size, sequence_length)
    ).to(device)

    attention_mask = torch.ones(
        batch_size,
        sequence_length,
        dtype=torch.long
    ).to(device)

    # 5. Kiểm tra Forward Pass
    with torch.no_grad():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)

    # 6. Kiểm tra kết quả
    print("\n========== FORWARD PASS TEST ==========")

    print("Input shape:", input_ids.shape)
    print("Logits shape:", logits.shape)
    print("Probabilities shape:", probabilities.shape)

    print("\nProbabilities:")
    print(probabilities)

    print("\nProbability sum:")
    print(probabilities.sum(dim=1))

    predictions = torch.argmax(logits, dim=-1)

    print("\nPredicted labels:")
    print(predictions)

    # 7. Assertions
    assert logits.shape == (batch_size, 7)
    assert probabilities.shape == (batch_size, 7)

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(batch_size, device=device),
        atol=1e-5
    )

    print("\nMODEL INITIALIZATION TEST: PASSED")


if __name__ == "__main__":
    test_model()
