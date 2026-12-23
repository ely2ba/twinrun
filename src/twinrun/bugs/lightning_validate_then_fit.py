"""After validate(ckpt_path=...), fit() continues the early stopping of the old run and stops far too early."""
import logging
import os

import lightning
import torch
from lightning.pytorch.callbacks import EarlyStopping

import twinrun
from twinrun.bugs import folder

LINK = None
SHOWS = "same"

random = torch.Generator().manual_seed(0)
x, slope = torch.randn(32, 6, generator=random), torch.randn(6, 1, generator=random)
old = torch.utils.data.DataLoader([*zip(x, x @ slope)], batch_size=8)
new = torch.utils.data.DataLoader([*zip(x, x @ slope + 1 + torch.randn(32, 1, generator=random))], batch_size=8)
saved = os.path.join(folder(), "old.ckpt")


class Model(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(6, 1)

    def training_step(self, batch, i):
        return ((self.layer(batch[0]) - batch[1]) ** 2).mean()

    def validation_step(self, batch, i):
        self.log("val_loss", ((self.layer(batch[0]) - batch[1]) ** 2).mean())

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.05)


def trainer(epochs):
    return lightning.Trainer(max_epochs=epochs, accelerator="cpu", callbacks=[EarlyStopping("val_loss", patience=3)], logger=False,
                             enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)


def make(measure_first=False):
    """Trains the old model further, on new data."""
    model, new_trainer = Model(), trainer(epochs=8)
    model.load_state_dict(torch.load(saved, weights_only=False)["state_dict"])
    if measure_first:                                                      # how good is the old model? This loads the same weights
        new_trainer.validate(model, new, ckpt_path=saved, verbose=False)
    return new_trainer, model, new, new


def check():
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    first = trainer(epochs=60)
    first.fit(Model(), old, old)
    first.save_checkpoint(saved)
    return twinrun.check(make, same=[{"measure_first": True}], skip=["restart"])


if __name__ == "__main__":
    print(check())
