"""If swa_epoch_start is later than the last epoch, StochasticWeightAveraging gives you back the untrained model."""
import lightning
import torch
from lightning.pytorch.callbacks import StochasticWeightAveraging

import twinrun

LINK = "https://github.com/Lightning-AI/pytorch-lightning/issues/22328"     # the same in a similar class
SHOWS = "weights move"


class Model(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(6, 1)

    def training_step(self, batch, i):
        return ((self.layer(batch[0]) - batch[1]) ** 2).mean()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05)


def make():
    random = torch.Generator().manual_seed(0)
    data = [(torch.randn(6, generator=random), torch.randn(1, generator=random)) for _ in range(16)]
    average = StochasticWeightAveraging(swa_lrs=0.01, swa_epoch_start=20)               # 12 steps are over before epoch 20
    trainer = lightning.Trainer(max_steps=12, callbacks=[average], accelerator="cpu")
    return trainer, Model(), torch.utils.data.DataLoader(data, batch_size=4)


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
