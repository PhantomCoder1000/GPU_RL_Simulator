## test_gpu.py
import torch

print("=" * 50)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)
    vram = properties.total_memory / (1024**3)

    print(f"VRAM: {vram:.2f} GB")
else:
    print("ERROR: GPU CUDA support is not working!")

print("=" * 50)