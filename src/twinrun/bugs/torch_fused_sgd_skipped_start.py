"""Fused SGD with momentum reads uninitialized memory if the loss scaler skips the very first update.

The result is random: nothing happens, the first step is wrong, or the weights become NaN. To make it visible every time, twinrun
lets PyTorch fill uninitialized memory with NaN."""
import torch

import twinrun

LINK = "https://github.com/pytorch/pytorch/issues/201615"
SHOWS = "broken batch"


class Training:
    def __init__(self):
        self.model = torch.nn.Linear(6, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1, momentum=0.9, fused=True)
        self.scaler = torch.amp.GradScaler("cpu")

    def step(self, batch):
        x, y = batch
        self.scaler.scale(torch.nn.functional.mse_loss(self.model(x), y)).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches)


if __name__ == "__main__":
    print(check())
