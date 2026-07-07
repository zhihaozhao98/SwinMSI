"""Minimal smoke test for the SwinMSI environment.

Builds the SwinMSI model and runs a single 4x forward pass on a random
64x64 patch. It needs no data and no trained weights, so it only verifies
that the environment (torch, einops, ...) and the model code are installed
and run correctly.

    uv run python examples/smoke_test.py
"""
import os
import sys

# make the repository root importable regardless of the working directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.swinir import swinir_classical_x4


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # SwinMSI backbone used in the paper: SwinIR-Classical (embed_dim 180, six RSTB)
    model = swinir_classical_x4(in_chans=1, img_size=64, upscale=4).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    lr = torch.randn(1, 1, 64, 64, device=device)  # one 64x64 low-resolution ion-image patch
    with torch.no_grad():
        sr = model(lr)

    print(f"device            : {device}")
    print(f"torch             : {torch.__version__}")
    print(f"SwinMSI parameters: {n_params:.1f} M")
    print(f"input  (LR) shape : {tuple(lr.shape)}")
    print(f"output (SR) shape : {tuple(sr.shape)}")
    assert sr.shape[-1] == 4 * lr.shape[-1] and sr.shape[-2] == 4 * lr.shape[-2], "4x upscaling failed"
    print("OK: environment and model run correctly (4x super-resolution).")


if __name__ == "__main__":
    main()
