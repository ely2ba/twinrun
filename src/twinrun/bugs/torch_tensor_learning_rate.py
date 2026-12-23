"""ReduceLROnPlateau with the learning rate as a tensor: with 3 parameter groups, it is lowered 3 times instead of once.

PyTorch's recipe for compiled optimizers uses such a tensor. All groups then share it, and every change applies to all of them.
Schedules that set a different rate for each group end up with one rate for all."""
import torch

import twinrun

LINK = None
SHOWS = "same"


class Training:
    """The usual two groups: weight decay for matrices, none for biases."""
    def __init__(self, tensor=False):
        self.model = torch.nn.Linear(6, 1)
        groups = [{"params": [self.model.weight], "weight_decay": 0.01}, {"params": [self.model.bias], "weight_decay": 0.0}]
        self.optimizer = torch.optim.AdamW(groups, lr=torch.tensor(0.01) if tensor else 0.01)
        self.schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, factor=0.5, patience=1)

    def step(self, batch):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.model(x), y)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.schedule.step(loss.item())


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches, same=[{"tensor": True}])


if __name__ == "__main__":
    print(check())
