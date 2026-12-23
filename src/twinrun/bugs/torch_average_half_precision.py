"""AveragedModel in bfloat16: with an EMA decay of 0.999, most of the averaged weights never change."""
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import twinrun

LINK = None
SHOWS = "precision"


class Training:
    def __init__(self):
        self.model = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)).to(torch.bfloat16)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.average = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(0.999))

    def step(self, batch):
        x, y = (t.bfloat16() for t in batch)
        self.optimizer.zero_grad()
        ((self.model(x) - y) ** 2).mean().backward()
        self.optimizer.step()
        self.average.update_parameters(self.model)


def check():
    random = torch.Generator().manual_seed(0)
    batches = [(torch.randn(8, 6, generator=random), torch.randn(8, 1, generator=random)) for _ in range(12)]
    return twinrun.check(Training, batches)


if __name__ == "__main__":
    print(check())
