"""Runtime device selection.

The local PyCharm environment is expected to use CPU.
The Colab GPU notebook will select CUDA when available.
"""
import torch


def get_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


if __name__ == "__main__":
    device = get_device(prefer_gpu=True)
    print("Selected device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
