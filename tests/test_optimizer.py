import pytest
import torch

import twinrun

torch.set_num_threads(1)


@pytest.mark.parametrize("make", [
    lambda p: torch.optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True),
    lambda p: torch.optim.AdamW(p, lr=0.01, foreach=True),
    lambda p: torch.optim.Adafactor(p, lr=0.01),
    lambda p: torch.optim.RMSprop(p, lr=0.01, centered=True),
    lambda p: torch.optim.LBFGS(p, max_iter=2),
    lambda p: torch.optim.Muon(p, lr=0.01),
])
def test_healthy_optimizers(make):
    report = twinrun.check_optimizer(make, lambda opt: torch.optim.lr_scheduler.PolynomialLR(opt, total_iters=12))
    assert report.ok, report
    assert report["restart"].status == "ok"


class Signs(torch.optim.Optimizer):
    """Moves every weight by the sign of its averaged gradient, and keeps the averages outside of its state."""

    def __init__(self, params, lr):
        super().__init__(params, {"lr": lr})
        self.averages = {}

    @torch.no_grad()
    def step(self):
        for p in self.param_groups[0]["params"]:
            average = self.averages.setdefault(p, torch.zeros_like(p))
            average.lerp_(p.grad, 0.1)
            p.add_(average.sign(), alpha=-self.param_groups[0]["lr"])


def test_state_outside_of_the_state_dict_and_a_permanent_stop():
    report = twinrun.check_optimizer(lambda p: Signs(p, lr=0.01))
    assert {r.check for r in report.failed} == {"restart", "broken batch"}, report
    assert "something I can't see" in report["restart"].text
