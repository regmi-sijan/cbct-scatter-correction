"""Stage 0: check that PyTorch can train a small network on the CPU.

Run:  python scripts/stage0_check_pytorch.py     (needs: pip install torch)
Writes results/stage0/pytorch_check.json

PyTorch is used only in Stage 5, so it is not needed for the other scripts.
The task is made up: learn to blur random images. It uses no scatter data and
says nothing about how well Stage 5 will work.
"""
import json
import os
import platform
import time
from pathlib import Path

import torch
from torch import nn

OUT = Path(__file__).resolve().parents[1] / "results" / "stage0" / "pytorch_check.json"


def main(steps=300, batch=16):
    torch.manual_seed(1)
    x = torch.randn(256, 1, 30, 40)  # same 30 x 40 grid as the planned scatter images
    blur = nn.AvgPool2d(5, stride=1, padding=2, count_include_pad=False)
    y = blur(x)
    train_x, train_y, test_x, test_y = x[:192], y[:192], x[192:], y[192:]
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                        nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                        nn.Conv2d(16, 1, 3, padding=1))
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-3)

    def test_error():
        with torch.no_grad():
            return float(nn.functional.mse_loss(net(test_x), test_y))

    before, t0 = test_error(), time.time()
    for _ in range(steps):
        pick = torch.randint(0, len(train_x), (batch,))
        loss = nn.functional.mse_loss(net(train_x[pick]), train_y[pick])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    result = dict(label="SIMULATED - tool check only, not a research result",
                  torch=torch.__version__, python=platform.python_version(), cpus=os.cpu_count(),
                  gpu_used=False, steps=steps, train_s=round(time.time() - t0, 1),
                  test_error_before=before, test_error_after=test_error(),
                  error_if_it_always_guessed_zero=float((test_y**2).mean()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
