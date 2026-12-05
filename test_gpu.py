
import torch

print("========== GPU ENVIRONMENT TEST ==========")

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)

if torch.cuda.is_available():

    print("GPU count:", torch.cuda.device_count())
    print("GPU name:", torch.cuda.get_device_name(0))

    # Kiểm tra tính toán trên GPU
    x = torch.randn(1000, 1000, device="cuda")
    y = torch.randn(1000, 1000, device="cuda")

    z = torch.mm(x, y)

    print("Tensor device:", z.device)
    print("Tensor shape:", z.shape)

    print("\nGPU TEST: PASSED")

else:
    print("\nGPU TEST: FAILED")
