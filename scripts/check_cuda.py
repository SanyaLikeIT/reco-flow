"""Verify real CUDA computation and autograd before starting GPU experiments."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import torch


def check_cuda() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable: verify nvidia-smi and install a CUDA-enabled PyTorch wheel"
        )
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    value = torch.randn(512, 512, device="cuda", requires_grad=True)
    result = value @ value.T
    loss = result.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert result.is_cuda and value.grad.is_cuda
    assert torch.isfinite(result).all() and torch.isfinite(value.grad).all()
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    device = torch.cuda.get_device_properties(0)
    return {
        "python": platform.python_version(),
        "kernel": platform.release(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "driver": driver,
        "gpu": device.name,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "vram_mib": device.total_memory / 2**20,
        "result_device": str(result.device),
        "gradient_device": str(value.grad.device),
        "finite_forward": True,
        "finite_backward": True,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check_cuda()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
