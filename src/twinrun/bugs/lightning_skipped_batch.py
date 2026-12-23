"""16-bit training: if you skip the last batch before an update (return None), the gradients of the other batches are lost too."""
import lightning
import torch
from lightning.pytorch.plugins.precision import MixedPrecision

import twinrun

LINK = None
SHOWS = "same"


class Model(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(6, 1)

    def training_step(self, batch, i):
        x, y = batch
        return None if i % 4 == 3 else ((self.layer(x) - y) ** 2).mean()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=0.01)


def make(precision=32):
    plugin = MixedPrecision("16-mixed", "cpu", torch.amp.GradScaler("cpu", init_scale=256.0)) if precision == 16 else None
    trainer = lightning.Trainer(max_epochs=1, accumulate_grad_batches=2, accelerator="cpu", plugins=plugin)
    random = torch.Generator().manual_seed(0)
    data = [(torch.randn(6, generator=random), torch.randn(1, generator=random)) for _ in range(48)]
    return trainer, Model(), torch.utils.data.DataLoader(data, batch_size=4)


def check():
    return twinrun.check(make, same=[{"precision": 16}], skip=["restart"])


if __name__ == "__main__":
    print(check())
