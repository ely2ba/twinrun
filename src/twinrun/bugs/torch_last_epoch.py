"""Resuming CosineAnnealingWarmRestarts with last_epoch, as documented, continues with a wrong learning rate (T_mult=2).

With T_mult=2 every cycle is longer than the one before, but a schedule built with last_epoch acts as if it were still in the first.
StepLR, MultiStepLR and ConstantLR have a smaller bug: a restart right on a milestone applies the change twice."""
import torch

import twinrun

LINK = None
SHOWS = "restart"


class Training:
    def __init__(self):
        self.model = torch.nn.Linear(6, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.schedule = self.make_schedule()
        self.epoch = 0

    def make_schedule(self, last_epoch=-1):
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=2, T_mult=2, last_epoch=last_epoch)

    def step(self, batch):
        x, y = batch
        torch.nn.functional.mse_loss(self.model(x), y).backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.schedule.step()
        self.epoch += 1

    def save(self, path):
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "epoch": self.epoch}, path)

    def load(self, path):
        saved = torch.load(path)
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.epoch = saved["epoch"]
        self.schedule = self.make_schedule(last_epoch=self.epoch - 1)          # the index of the last epoch, counted from 0


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches)


if __name__ == "__main__":
    print(check())
