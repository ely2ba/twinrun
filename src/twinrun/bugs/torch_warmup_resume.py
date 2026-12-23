"""Warmup with the learning rate as a tensor: after a restart, the learning rate followed a different schedule."""
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

import twinrun

LINK = "https://github.com/pytorch/pytorch/issues/162359"
SHOWS = "restart"


def schedule(optimizer):
    return SequentialLR(optimizer, [LinearLR(optimizer, 0.1, total_iters=4), CosineAnnealingLR(optimizer, 8)], milestones=[4])


def check():
    return twinrun.check_optimizer(lambda params: torch.optim.AdamW(params, lr=torch.tensor(0.01)), schedule)


if __name__ == "__main__":
    print(check())
