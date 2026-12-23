"""clip_gradients() with 16-mixed in manual optimization clips far too hard, because the gradients are still scaled up."""
import lightning
import torch
from lightning.pytorch.plugins.precision import MixedPrecision

import twinrun

LINK = "https://github.com/Lightning-AI/pytorch-lightning/issues/18089"
SHOWS = "same"


class Model(lightning.LightningModule):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False
        self.layer = torch.nn.Linear(6, 1)

    def training_step(self, batch, i):                       # the order of calls shown in Lightning's documentation
        x, y = batch
        optimizer = self.optimizers()
        optimizer.zero_grad()
        self.manual_backward(((self.layer(x) - y) ** 2).mean())
        self.clip_gradients(optimizer, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
        optimizer.step()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def make(precision=32):
    plugin = MixedPrecision("16-mixed", "cpu", torch.amp.GradScaler("cpu", init_scale=256.0)) if precision == 16 else None
    trainer = lightning.Trainer(max_epochs=1, accelerator="cpu", plugins=plugin)
    random = torch.Generator().manual_seed(0)
    data = [(torch.randn(6, generator=random), torch.randn(1, generator=random)) for _ in range(48)]
    return trainer, Model(), torch.utils.data.DataLoader(data, batch_size=4)


def check():
    return twinrun.check(make, same=[{"precision": 16}], skip=["restart"])


if __name__ == "__main__":
    print(check())
