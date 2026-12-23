"""Checking an optimizer or a learning rate schedule on its own, on a small network with every common shape of weight."""
from __future__ import annotations

from .checks import check
from .report import Report


def check_optimizer(make_optimizer, make_scheduler=None, steps=12, **options) -> Report:
    """Does this PyTorch optimizer survive a restart, does it move every weight, does it freeze after one bad batch?

        twinrun.check_optimizer(lambda params: MyOptimizer(params, lr=1e-3))
        twinrun.check_optimizer(lambda params: torch.optim.SGD(params, lr=0.1), lambda opt: MySchedule(opt, warmup=4))

    A checkpoint here is what everybody writes: the state_dict() of the model, the optimizer and the schedule."""
    import inspect

    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 4, 3)
            self.norm = torch.nn.LayerNorm(16)
            self.hidden = torch.nn.Linear(16, 12)
            self.out = torch.nn.Linear(12, 3, bias=False)
            self.scale = torch.nn.Parameter(torch.ones(()))

        def forward(self, x):
            return self.out(torch.tanh(self.hidden(self.norm(self.conv(x).flatten(1))))) * self.scale

    class Training:
        def __init__(self):
            self.model = Net()
            try:
                self.optimizer = make_optimizer(self.model.parameters())
            except ValueError:                                 # Muon and others only take matrices
                for p in self.model.parameters():
                    p.requires_grad_(p.ndim == 2)
                self.optimizer = make_optimizer([p for p in self.model.parameters() if p.requires_grad])
            self.scheduler = make_scheduler(self.optimizer) if make_scheduler else None
            self.mode("train")

        def mode(self, name):                                  # schedule-free optimizers are switched like a model
            if callable(getattr(self.optimizer, name, None)):
                getattr(self.optimizer, name)()

        def step(self, batch):
            def loss():
                self.optimizer.zero_grad()
                value = torch.nn.functional.mse_loss(self.model(batch[0]), batch[1])
                value.backward()
                return value
            closure = inspect.signature(self.optimizer.step).parameters.get("closure")
            if closure and closure.default is closure.empty:   # LBFGS calls it several times
                self.optimizer.step(loss)
            else:
                loss()
                self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()

        def save(self, path):
            self.mode("eval")
            torch.save([p.state_dict() for p in (self.model, self.optimizer, self.scheduler) if p], path)
            self.mode("train")

        def load(self, path):
            saved = torch.load(path, weights_only=False)
            for part, state in zip([p for p in (self.model, self.optimizer, self.scheduler) if p], saved):
                part.load_state_dict(state)
            self.mode("train")

    random = torch.Generator().manual_seed(0)
    batches = [(torch.randn(8, 2, 4, 4, generator=random), torch.randn(8, 3, generator=random)) for _ in range(steps)]
    return check(Training, batches, **options)
