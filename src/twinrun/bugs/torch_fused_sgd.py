"""Fused SGD on the CPU didn't update most half precision weights."""
import torch

import twinrun

LINK = "https://github.com/pytorch/pytorch/issues/191763"
SHOWS = "same"


class Training:
    def __init__(self, fused=False):
        self.model = torch.nn.Linear(16, 4).to(torch.bfloat16)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1, fused=fused)

    def step(self, batch):
        x, y = batch
        ((self.model(x) - y) ** 2).mean().backward()
        self.optimizer.step()
        self.optimizer.zero_grad()


def check():
    batches = [(torch.randn(4, 16, dtype=torch.bfloat16), torch.randn(4, 4, dtype=torch.bfloat16)) for _ in range(8)]
    return twinrun.check(Training, batches, same=[{"fused": True}])


if __name__ == "__main__":
    print(check())
