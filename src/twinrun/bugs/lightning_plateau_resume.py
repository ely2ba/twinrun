"""Every restart at the end of an epoch makes ReduceLROnPlateau forget one epoch, so the learning rate goes down too late."""
import lightning
import torch

import twinrun

LINK = "https://github.com/Lightning-AI/pytorch-lightning/issues/7637"     # "design limitation": the file is written too early
SHOWS = "restart"


class Model(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(6, 1)

    def training_step(self, batch, i):
        return ((self.layer(batch[0]) - batch[1]) ** 2).mean()

    def validation_step(self, batch, i):
        self.log("val_loss", 1.0)                                          # it has stopped getting better

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=0.1)
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": schedule, "monitor": "val_loss"}}


def make():
    random = torch.Generator().manual_seed(0)
    data = [(torch.randn(6, generator=random), torch.randn(1, generator=random)) for _ in range(4)]
    loader = torch.utils.data.DataLoader(data, batch_size=4)               # one batch per epoch: every restart is at its end
    return lightning.Trainer(max_epochs=12, accelerator="cpu"), Model(), loader, loader


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
