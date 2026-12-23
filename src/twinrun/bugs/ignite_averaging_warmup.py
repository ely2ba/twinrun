"""EMAHandler ignores the warmup you set if you give the average its own name."""
import torch
from ignite.engine import Engine
from ignite.handlers import EMAHandler

import twinrun

LINK = "https://github.com/pytorch/ignite/pull/3834"
SHOWS = "different"


class Training:
    def __init__(self, momentum_warmup=None):
        self.model = torch.nn.Linear(6, 1)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.05)

        def update(engine, batch):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(self.model(batch[0]), batch[1]).backward()
            optimizer.step()
        self.engine = Engine(update)
        average = EMAHandler(self.model, momentum=0.0002, momentum_warmup=momentum_warmup, warmup_iters=6)
        average.attach(self.engine, name="average")            # with the default name, "ema_momentum", the warm-up works
        self.average = average.ema_model

    def step(self, batch, i):
        self.engine.run([batch], max_epochs=i + 1)


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches, different=[{"momentum_warmup": 0.5}])


if __name__ == "__main__":
    print(check())
