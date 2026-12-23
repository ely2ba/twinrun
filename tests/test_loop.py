"""A healthy training must pass, and each planted mistake must be found by the right check and named in its text."""
import copy
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.utils import prune

import twinrun

torch.set_num_threads(1)
random = torch.Generator().manual_seed(0)
BATCHES = [(torch.randn(4, 6, generator=random), torch.randn(4, 1, generator=random)) for _ in range(12)]


class Training:
    """Adam with a schedule, three small batches per update, clipping, and a check that skips broken gradients."""
    dropout = 0.0

    def __init__(self, accumulate=3, lr=0.01):
        self.k = accumulate
        self.model = torch.nn.Sequential(
            torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Dropout(self.dropout), torch.nn.Linear(8, 1))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)

    def loss(self, x, y):
        return ((self.model(x) - y) ** 2).mean() / self.k

    def step(self, batch, i):
        self.loss(*batch).backward()
        if (i + 1) % self.k == 0:
            self.update()

    def update(self):
        if torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0).isfinite():
            self.optimizer.step()
            self.schedule.step()
        self.optimizer.zero_grad()

    def parts(self):
        return {"model": self.model, "optimizer": self.optimizer, "schedule": self.schedule}

    def save(self, path):
        states = {name: part.state_dict() for name, part in self.parts().items()}
        torch.save(states | {"grads": [p.grad for p in self.model.parameters()]}, path)

    def load(self, path):
        saved = torch.load(path)
        for name, part in self.parts().items():
            part.load_state_dict(saved[name])
        for p, grad in zip(self.model.parameters(), saved["grads"]):
            p.grad = grad


def check(training, **options):
    return twinrun.check(training, BATCHES, accumulate=3, **options)


def test_healthy_training_passes_every_check():
    report = check(Training)
    assert [r.check for r in report.results] == ["same twice", "weights move", "old gradients", "restart", "batch order",
                                                 "accumulation", "broken batch", "running longer"]
    assert all(r.status == "ok" for r in report.results if r.check != "broken batch"), report
    assert "throws away the 2 good ones" in report["broken batch"].text
    assert report.ok and "No silent problem found" in str(report)


def test_dropout_is_not_mistaken_for_a_bug():
    class WithDropout(Training):
        dropout = 0.3
    report = check(WithDropout)
    assert report.ok, report
    assert report["accumulation"].status == "ok"


@pytest.mark.parametrize("forgotten, named", [
    ("optimizer", "optimizer state"), ("schedule", "learning rate schedule"), ("grads", "gradients")])
def test_restart_names_what_the_checkpoint_forgot(forgotten, named):
    class Forgetful(Training):
        def load(self, path):
            saved = torch.load(path)
            for name, part in self.parts().items():
                if name != forgotten:
                    part.load_state_dict(saved[name])
            for p, grad in zip(self.model.parameters(), saved["grads"]):
                p.grad = None if forgotten == "grads" else grad
    report = check(Forgetful)
    assert [r.check for r in report.failed] == ["restart"], report
    assert named in report["restart"].text
    if forgotten == "grads":
        assert "in the middle of collecting 3 batches" in report["restart"].text


def test_saving_that_leaves_the_model_in_eval_mode():
    class Careless(Training):
        dropout = 0.3

        def save(self, path):
            self.model.eval()
            super().save(path)
    assert "Saving a checkpoint changes the training" in check(Careless)["restart"].text


def test_evaluation_that_leaves_the_model_in_eval_mode():
    class Careless(Training):
        dropout = 0.3

        def evaluate(self):
            self.model.eval()
            self.model(BATCHES[0][0])
    result = check(Careless)["evaluating"]
    assert result.status == "FAIL" and "left different: training mode (model.training)" in result.text, result


def test_weights_that_every_pass_puts_in_order():
    class Bounded(Training):
        """Each pass first cuts the weights back to a largest size, so evaluating and saving do it too. That is harmless."""
        def bound(self):
            for p in self.model.parameters():
                p.data /= max(1.0, p.detach().norm().item() / 0.5)

        def loss(self, x, y):
            self.bound()
            return super().loss(x, y)

        def evaluate(self):
            self.bound()

        def save(self, path):
            self.bound()
            super().save(path)
    report = check(Bounded)
    assert report["evaluating"].status == report["restart"].status == "ok", report


def test_gradients_that_are_never_cleared():
    class Leaks(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: min(1.0, step / 2))    # starts at 0

        def update(self):
            self.optimizer.step()
            self.schedule.step()
    report = check(Leaks)
    assert [r.check for r in report.failed] == ["old gradients"] and "zero_grad() missing" in report.failed[0].text, report


class TwoNetworks:
    """A generator and its critic. The generator's loss also leaves gradients in the critic."""
    clear_first = True

    def __init__(self):
        self.maker = torch.nn.Linear(1, 6)
        self.critic = torch.nn.Sequential(torch.nn.Linear(6, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
        self.maker_optimizer = torch.optim.SGD(self.maker.parameters(), lr=0.05)
        self.critic_optimizer = torch.optim.SGD(self.critic.parameters(), lr=0.05)

    def step(self, batch):
        real, noise = batch
        if self.clear_first:
            self.critic_optimizer.zero_grad()
        (self.critic(self.maker(noise).detach()) - self.critic(real)).mean().backward()
        self.critic_optimizer.step()
        self.critic_optimizer.zero_grad()
        self.maker_optimizer.zero_grad()
        (-self.critic(self.maker(noise))).mean().backward()
        self.maker_optimizer.step()


def test_gradients_that_another_loss_left_behind():
    class Leaks(TwoNetworks):
        clear_first = False
    assert twinrun.check(TwoNetworks, BATCHES)["old gradients"].status == "ok"
    result = twinrun.check(Leaks, BATCHES)["old gradients"]
    assert result.status == "FAIL" and "leave gradients in another" in result.text, result


@pytest.mark.parametrize("k, told", [(1, True), (3, True), (3, False)])
def test_an_update_that_comes_before_the_next_gradients(k, told):
    class UpdatesFirst(Training):
        def step(self, batch, i):
            if i and i % self.k == 0:
                self.update()
            self.loss(*batch).backward()
    report = twinrun.check(lambda: UpdatesFirst(k), BATCHES, accumulate=k if told else 1, skip=("restart",))
    assert report.ok and report["old gradients"].status == "skip", report


def test_loss_not_divided_by_the_number_of_small_batches():
    class NotDivided(Training):
        def loss(self, x, y):
            return ((self.model(x) - y) ** 2).mean()

        def update(self):
            self.optimizer.step()
            self.optimizer.zero_grad()
    result = check(NotDivided)["accumulation"]
    assert result.status == "note" and "3 times too big" in result.text                    # Adam hides the factor

    class WithSGD(NotDivided):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
    result = check(WithSGD)["accumulation"]
    assert result.status == "FAIL" and "3 times too big" in result.text

    class Clipped(WithSGD):
        def update(self):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1e-3)
            super().update()
    result = check(Clipped)["accumulation"]
    assert result.status == "note" and "3 times too big" in result.text and "evens it out" in result.text, result


def test_batch_norm():
    class BatchNorm(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.model.insert(1, torch.nn.BatchNorm1d(8, affine=False))

        def step(self, batch, i):
            self.model.train()
            super().step(batch, i)

    class NotDivided(BatchNorm):
        def loss(self, x, y):
            return super().loss(x, y) * self.k

        def update(self):
            self.optimizer.step()
            self.optimizer.zero_grad()
    report = check(BatchNorm)
    assert "BatchNorm1d held still" in report["accumulation"].text and report["accumulation"].status == "ok", report
    assert report.ok and "NaN among its inputs" in report["broken batch"].text and "running_mean" in report["broken batch"].text
    assert "3 times too big" in check(NotDivided)["accumulation"].text


def test_accumulate_that_does_not_fit_the_training():
    report = twinrun.check(Training, BATCHES)
    assert "only change every 3 batches" in report["weights move"].text and report["weights move"].status == "note"
    report = twinrun.check(lambda accumulate=4: Training(3), BATCHES, accumulate=4)
    assert "change after batch 3, 6, 9 and 12" in report["weights move"].text and report["accumulation"].status == "skip"

    class OneTooEarly(Training):
        def step(self, batch, i):
            self.loss(*batch).backward()
            if i % self.k == 0:
                self.update()
    assert "change after batch 1, 4, 7 and 10" in check(OneTooEarly)["weights move"].text


def test_weight_decay_with_every_small_batch():
    class Decays(Training):
        def step(self, batch, i):
            super().step(batch, i)
            if (i + 1) % self.k:
                with torch.no_grad():
                    for p in self.model.parameters():
                        p.mul_(0.99)
    report = check(Decays)
    assert "change after batch 1, 2, 3, 4, 5, 6 and 6 more" in report["weights move"].text, report
    result = report["accumulation"]
    assert result.status == "FAIL" and "already change after batch 1, when no update is due yet" in result.text, report


def test_schedule_that_moves_with_every_small_batch():
    class EveryBatch(Training):
        def step(self, batch, i):
            super().step(batch, i)
            if (i + 1) % self.k:
                self.schedule.step()
    result = check(EveryBatch)["accumulation"]
    assert result.status == "FAIL" and "The learning rate isn't the same either" in result.text, result


def test_layers_that_change_a_buffer_in_every_pass():
    class Spectral(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            torch.nn.utils.parametrizations.spectral_norm(self.model[0])
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)
    report = check(Spectral)
    assert report.ok and report["batch order"].status == "ok", report
    assert report["accumulation"].status == "ok" and "SpectralNorm held still" in report["accumulation"].text, report


def test_lower_precision_as_a_setting():
    class Precise(Training):
        def __init__(self, dtype=torch.float32, mistake=1):
            super().__init__(1)
            self.dtype, self.mistake = dtype, mistake
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.05)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=12)

        def loss(self, x, y):
            with torch.autocast("cpu", self.dtype, enabled=self.dtype != torch.float32):
                loss = super().loss(x, y)
            return loss / (1 if self.dtype == torch.float32 else self.mistake)
    for mistake, status in (1, "ok"), (4, "FAIL"):
        report = twinrun.check(lambda dtype=torch.float32: Precise(dtype, mistake), BATCHES, same=[{"dtype": torch.bfloat16}])
        assert report["same"].status == status, report


def test_accumulation_in_low_precision():
    class Low(Training):
        def __init__(self, accumulate=3, divide=True):
            super().__init__(accumulate)
            self.divide = divide
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.05, momentum=0.9)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)

        def step(self, batch, i):
            with torch.autocast("cpu", torch.bfloat16):
                loss = self.loss(*batch)
            (loss if self.divide else loss * self.k).backward()
            if (i + 1) % self.k == 0:
                self.update()

        def update(self):
            self.optimizer.step()
            self.schedule.step()
            self.optimizer.zero_grad()
    assert check(Low)["accumulation"].status == "ok"
    assert "3 times too big" in check(lambda accumulate=3: Low(accumulate, divide=False))["accumulation"].text


def test_small_batches_that_are_thrown_away():
    class ClearsTooEarly(Training):
        def step(self, batch, i):
            if (i + 1) % self.k == 0:
                self.optimizer.zero_grad()
            super().step(batch, i)
    report = check(ClearsTooEarly)
    assert "has no effect at all" in report["batch order"].text and report["accumulation"].status == "FAIL", report


def test_small_batches_of_different_size_weighed_the_same():
    sizes = [2, 5, 3, 7, 1, 4, 6, 2, 3, 5, 1, 8]
    batches = [(torch.randn(n, 6, generator=random), torch.randn(n, 1, generator=random)) for n in sizes]
    result = twinrun.check(Training, batches, accumulate=3)["accumulation"]
    assert result.status == "FAIL" and "aren't weighed right" in result.text


def test_a_state_that_goes_from_batch_to_batch():
    class ReadsOn(Training):
        """The small batches follow each other, as the pieces of a long text."""
        state = torch.zeros(4, 6)

        def loss(self, x, y):
            self.state = torch.tanh(x + self.state)
            return super().loss(self.state, y)
    report = check(ReadsOn, skip=["restart", "broken batch"])
    assert report.ok and report["batch order"].status == "note" and report["accumulation"].status == "skip", report
    assert "carries state over from one batch to the next" in report["batch order"].text, report


def test_clipping_every_small_batch():
    class ClipsTooOften(Training):
        def step(self, batch, i):
            self.last = self.model(batch[0])                 # keeping a result is no reason for anything
            self.loss(*batch).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.05)
            if (i + 1) % self.k == 0:
                self.update()
    report = check(ClipsTooOften)
    assert {r.check for r in report.failed} == {"batch order", "accumulation"}, report
    assert "each small batch on its own" in report["accumulation"].text


def test_schedule_that_turns_around_after_the_end():
    class Cosine(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, 4)
    assert "goes up again" in check(Cosine)["running longer"].text


def test_weights_the_optimizer_never_got():
    class Partial(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.optimizer = torch.optim.AdamW(self.model[0].parameters(), lr=0.01)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)
    result = check(Partial)["weights move"]
    assert result.status == "note" and "model.3.weight" in result.text


def test_settings():
    report = check(Training, same=[{"lr": 0.01}, {"lr": 0.02}], different=[{"lr": 0.02}, {"lr": 0.01}])
    assert [(r.check, r.status) for r in report.results[-4:]] == [
        ("same", "ok"), ("same", "FAIL"), ("different", "ok"), ("different", "FAIL")]


def test_weights_that_hardly_move():
    class Slow(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-7)

        def loss(self, x, y):
            return super().loss(x, y) * self.k
    result = check(Slow)["accumulation"]
    assert result.status == "note" and "3 times too big" in result.text and "hardly move" in result.text, result
    result = check(Slow, same=[{"accumulate": 1}])["same"]                             # other updates, but who could see that?
    assert result.status == "skip" and "I can't tell" in result.text, result


def test_broken_batches():
    class NoGuard(Training):
        def update(self):
            self.optimizer.step()
            self.optimizer.zero_grad()
    assert "turns the weights into NaN, but you would notice" in check(NoGuard)["broken batch"].text

    class KeepsNaN(Training):                                # the gradients are only cleared after a good update
        def update(self):
            if torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0).isfinite():
                self.optimizer.step()
                self.optimizer.zero_grad()
    result = check(KeepsNaN)["broken batch"]
    assert result.status == "FAIL" and "from ever changing again" in result.text and "gradients" in result.text


def test_training_that_is_not_repeatable_is_reported_first():
    noise = np.random.default_rng()

    class Unseeded(Training):
        def loss(self, x, y):
            return super().loss(x + float(noise.normal()), y)
    report = check(Unseeded)
    assert [(r.check, r.status) for r in report.results] == [("same twice", "FAIL")]


def test_training_without_any_library():
    class Plain:
        def __init__(self):
            self.w, self.momentum = np.ones(6), np.zeros(6)

        def step(self, batch):
            x, y = batch
            self.grad, self.loss = x.T @ (x @ self.w - y) / len(x), np.square(x @ self.w - y).mean()
            self.momentum = 0.9 * self.momentum + self.grad
            self.w = self.w - 0.01 * self.momentum

        def save(self, path):
            np.save(path + ".npy", self.w)

        def load(self, path):
            self.w = np.load(path + ".npy")
    draw = np.random.default_rng(0)
    report = twinrun.check(Plain, [(draw.normal(size=(4, 6)), draw.normal(size=4)) for _ in range(8)])
    assert [r.check for r in report.failed] == ["restart"], report
    assert "Not restored: optimizer state (momentum). The weights are off by up to" in report["restart"].text


def test_raise_if_failed():
    check(Training).raise_if_failed()
    with pytest.raises(AssertionError, match="no effect at all"):
        check(Training, different=[{"lr": 0.01}]).raise_if_failed()


class OwnData(Training):
    """Draws its batches itself, like most scripts: shuffled, with a seed that is set at the top."""
    seeded = True

    def __init__(self, accumulate=3):
        if self.seeded:
            torch.manual_seed(1337)
        super().__init__(accumulate)
        self.loader = iter(torch.utils.data.DataLoader(torch.arange(48.0).reshape(48, 1), batch_size=4, shuffle=True))
        self.used = 0

    def next_batch(self):
        self.used += 1
        numbers = next(self.loader)
        return numbers.expand(4, 6) / 48, numbers / 48


def test_data_that_starts_over_after_a_restart():
    report = twinrun.check(OwnData, accumulate=3)
    assert [r.check for r in report.failed] == ["restart"], report
    assert "It starts over with the first batch" in report["restart"].text
    assert report["accumulation"].status == report["batch order"].status == "ok"

    report = twinrun.check(SkipsUsedBatches, accumulate=3)
    assert report.ok and report["restart"].status == "ok", report


class SkipsUsedBatches(OwnData):
    def save(self, path):
        super().save(path)
        torch.save(self.used, path + ".used")

    def load(self, path):
        super().load(path)
        for _ in range(torch.load(path + ".used")):
            self.next_batch()


class Augments(SkipsUsedBatches):
    """Goes on with the right examples, but changes them with random numbers that aren't saved."""
    def next_batch(self):
        x, y = super().next_batch()
        return x + torch.from_numpy(np.random.normal(size=(4, 6))).float(), y


class ShufflesAnew(OwnData):
    seeded = False


class ShufflesEveryEpochAnew(SkipsUsedBatches):
    """Two epochs of 6 batches, and a checkpoint only at the end of the first one."""
    seeded = False

    def __init__(self, accumulate=1):
        super().__init__(accumulate)
        self.loader = (x for _ in range(2) for x in torch.utils.data.DataLoader(
            torch.arange(24.0).reshape(24, 1), batch_size=4, shuffle=True))

    def save(self, path):
        if self.used == 6:
            super().save(path)


class Explores(SkipsUsedBatches):
    """Gets its data from a world that moves on by itself and isn't saved, as in reinforcement learning."""
    seeded, load = False, OwnData.load
    world = torch.zeros(4, 6)

    def next_batch(self):
        self.world = 0.9 * self.world + torch.randn(4, 6)
        return self.world, self.world[:, :1]


@pytest.mark.parametrize("kind, status, said", [
    (Augments, "ok", "because the checkpoint doesn't keep the random numbers"), (ShufflesAnew, "FAIL", "The order is drawn anew"),
    (ShufflesEveryEpochAnew, "ok", "The data come in another order, but nothing comes more often than it should"),
    (Explores, "note", "fine if there is no end to them, as in reinforcement learning")])
def test_other_data_after_a_restart(kind, status, said):
    result = twinrun.check(lambda: kind(1))["restart"]
    assert result.status == status and said in result.text, result


@pytest.mark.parametrize("kind, status", [(OwnData, "FAIL"), (SkipsUsedBatches, "ok")])
def test_batches_of_an_own_class(kind, status):
    class Batch:
        def __init__(self, x, y):
            self.x, self.y = x, y

    class Wraps(kind):
        def next_batch(self):
            return Batch(*super().next_batch())

        def step(self, batch, i):
            super().step((batch.x, batch.y), i)
    result = twinrun.check(lambda: Wraps(1))["restart"]
    assert result.status == status and ("It starts over with the first batch" in result.text) == (status == "FAIL"), result


def test_steps_that_change_their_batch():
    class Takes(Training):
        def step(self, batch, i):
            super().step((batch["x"].mul_(0.5), batch.pop("y")), i)
    report = twinrun.check(Takes, [{"x": x, "y": y} for x, y in BATCHES], accumulate=3)
    assert report.ok and report["accumulation"].status == "ok", report


def test_every_epoch_the_same_data():
    class SameAgain(OwnData):
        def next_batch(self):
            self.position = getattr(self, "position", -1) + 1
            return BATCHES[self.position % 4]
    report = twinrun.check(SameAgain, accumulate=3)
    assert "only 4 different batches" in report["data order"].text, report


def test_workers_that_all_make_the_same_batches():
    class Doubled(OwnData):
        def next_batch(self):
            self.position = getattr(self, "position", -1) + 1
            return BATCHES[self.position // 2]
    result = twinrun.check(Doubled, accumulate=3)["data order"]
    assert result.status == "FAIL" and "Every batch comes 2 times in a row" in result.text, result


def test_one_restart_fault_does_not_hide_another():
    class ForgetsTwoThings(Training):
        def save(self, path):
            super().save(path)
            saved = torch.load(path)
            saved["optimizer"]["state"] = {}
            saved["grads"] = [None] * len(saved["grads"])
            torch.save(saved, path)
    text = check(ForgetsTwoThings)["restart"].text
    assert "wherever you stop" in text and "optimizer state" in text and "accumulated gradients" in text, text


def test_data_drawn_from_the_global_random_numbers():
    class Sampled(OwnData):
        def next_batch(self):
            x = torch.randn(4, 6)
            return x, x[:, :1]

        def evaluate(self):
            torch.randn(4, 6)

    class Remembers(Sampled):
        def save(self, path):
            super().save(path)
            torch.save(torch.get_rng_state(), path + ".rng")

        def load(self, path):
            super().load(path)
            torch.set_rng_state(torch.load(path + ".rng"))
    result = twinrun.check(Sampled, accumulate=3)["restart"]
    assert result.status == "FAIL" and "All random numbers start from the same seed again" in result.text, result
    report = twinrun.check(Remembers, accumulate=3)
    assert report.ok and report["restart"].status == "ok", report
    assert "which data comes next" in report["evaluating"].text


class Attention(torch.nn.Module):
    """With what many language models have: a mask of -inf, and a key bias whose gradient is zero except for rounding."""
    def __init__(self):
        super().__init__()
        self.embed, self.out = torch.nn.Embedding(20, 16), torch.nn.Linear(16, 20)
        self.q, self.k, self.v = (torch.nn.Linear(16, 16) for _ in range(3))
        self.register_buffer("mask", torch.full((6, 6), float("-inf")).triu(1))

    def forward(self, x):
        x = self.embed(x)
        return self.out(x + (self.q(x) @ self.k(x).mT / 4 + self.mask).softmax(-1) @ self.v(x))


def test_language_model_and_compiling():
    ran = []

    def backend(graph, inputs):
        return lambda *args: ran.append(1) or graph(*args)

    class Language(Training):
        def __init__(self, accumulate=3, compiled=False, keep_both=False):
            super().__init__(accumulate)
            self.model = Attention()
            if compiled or keep_both:
                self.fast = torch.compile(self.model, backend=backend)
            if compiled and not keep_both:
                self.model = self.fast
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)

        def loss(self, x):
            return torch.nn.functional.cross_entropy(getattr(self, "fast", self.model)(x[:, :-1]).mT, x[:, 1:]) / self.k
    batches = [(torch.randint(20, (3, 7), generator=random),) for _ in range(12)]
    report = twinrun.check(Language, batches, accumulate=3, same=[{"compiled": True}, {"keep_both": True}])
    assert all(r.status == "ok" for r in report.results if r.check != "broken batch"), report
    assert "model.k.bias only move through rounding" in report["weights move"].text
    assert len(ran) == 2 * 12                                                  # the compiled code was really used


def test_parameters_kept_twice_and_groups_added_later():
    class Unfreezing(Training):
        def __init__(self, accumulate=3, keep=list):
            super().__init__(accumulate)
            self.kept = keep(self.model.parameters())
            self.optimizer = torch.optim.SGD(self.model[3].parameters(), lr=0.05)

        def step(self, batch, i):
            if i == 6:
                self.optimizer.add_param_group({"params": self.model[0].parameters(), "lr": 0.01})
            self.loss(*batch).backward()
            if (i + 1) % self.k == 0:
                self.optimizer.step()
                self.model.zero_grad()                         # the optimizer would leave out the layer it doesn't have yet
        save = load = None
    report = check(Unfreezing, same=[{"keep": iter}])
    assert report["same"].status == "ok" and "broke down" not in str(report), report


class WithAverage(Training):
    """Keeps an average of its weights next to the model, updated with the weights."""
    def __init__(self, accumulate=3):
        super().__init__(accumulate)
        self.ema = self.first_average()

    def first_average(self):
        return copy.deepcopy(self.model).requires_grad_(False)

    def averages(self):
        return list(self.ema.parameters())

    def follow(self):
        for average, p in zip(self.averages(), self.model.parameters()):
            average.lerp_(p.detach(), 0.1)

    def update(self):
        super().update()
        self.follow()

    def save(self, path):
        super().save(path)
        torch.save(self.averages(), path + ".ema")

    def load(self, path):
        super().load(path)
        for average, saved in zip(self.averages(), torch.load(path + ".ema")):
            average.copy_(saved)


class WithAverageInAClass(WithAverage):
    def first_average(self):
        return SimpleNamespace(shadow={k: p.detach().clone() for k, p in self.model.named_parameters()})

    def averages(self):
        return list(self.ema.shadow.values())


class WithAverageInAList(WithAverage):
    def first_average(self):
        return [p.detach().clone() for p in self.model.parameters()]

    def averages(self):
        return self.ema


@pytest.mark.parametrize("kind", [WithAverage, WithAverageInAClass, WithAverageInAList])
def test_averages_of_the_weights(kind):
    report = check(kind)
    assert report.ok and report["restart"].status == report["accumulation"].status == "ok", report

    class Forgets(kind):
        load = Training.load

    class TooOften(kind):
        def step(self, batch, i):
            super().step(batch, i)
            if (i + 1) % self.k:
                self.follow()
    report = check(Forgets)
    assert [r.check for r in report.failed] == ["restart"] and "averaged or frozen weights (ema" in report["restart"].text, report
    report = check(TooOften)
    assert [r.check for r in report.failed] == ["accumulation"], report
    assert "the same weights as one big batch, but not the same average" in report["accumulation"].text


def test_optimizer_memory_that_was_never_filled():
    class Unfilled(torch.optim.SGD):
        """As torch.optim.SGD(fused=True) with a skipped first update: https://github.com/pytorch/pytorch/issues/201615"""
        def step(self):
            for p in self.param_groups[0]["params"]:
                first = "momentum_buffer" not in self.state[p]
                memory = self.state[p].setdefault("momentum_buffer", torch.empty_like(p))
                if p.grad.isfinite().all():
                    memory.copy_(p.grad if first else 0.9 * memory + p.grad)
                    p.data.sub_(memory, alpha=0.05)

    class Training2(Training):
        def __init__(self, accumulate=1):
            super().__init__(accumulate)
            self.optimizer = Unfilled(self.model.parameters(), lr=0.05)

        def update(self):
            self.optimizer.step()
            self.optimizer.zero_grad()
    result = twinrun.check(Training2, BATCHES)["broken batch"]
    assert result.status == "FAIL" and "is skipped, but at step 2 the weights turn into NaN" in result.text, result


def test_evaluation_in_training_mode():
    class Evaluates(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.model[2] = torch.nn.BatchNorm1d(8)
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.05)

        def evaluate(self):
            with torch.no_grad():
                self.model(BATCHES[0][0])
    result = check(Evaluates)["evaluating"]
    assert result.status == "FAIL" and "model.2.running_mean" in result.text and "training mode" in result.text, result


class Scored(Training):
    dropout, off, at_random = 0.3, True, False

    def evaluate(self):
        self.model.train(not self.off)
        x, y = BATCHES[torch.randint(12, ()) if self.at_random else 0]
        with torch.no_grad():
            score = {"loss": self.loss(x, y), "seconds": time.time()}
        self.model.train()
        return score


@pytest.mark.parametrize("off, at_random, status, said", [
    (True, False, "ok", "doesn't change the training."), (True, True, "note", "fine if it picks its data at random"),
    (False, False, "FAIL", "Dropout is still on"), (False, True, "FAIL", "Dropout is still on")])
def test_dropout_during_evaluation(off, at_random, status, said):
    result = check(type("Case", (Scored,), {"off": off, "at_random": at_random}))["evaluating"]
    assert result.status == status and said in result.text, result


def test_a_wrong_argument():
    with pytest.raises(TypeError, match="same= takes a list of settings"):
        check(Training, same=[Training])


def test_a_restart_that_forgets_while_layers_are_frozen():
    class Unfreezing(Training):
        """The first layer starts frozen and is trained from step 7 on."""
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.model[0].requires_grad_(False)

        def step(self, batch, i):
            self.model[0].requires_grad_(i >= 6)
            super().step(batch, i)

        def load(self, path):
            super().load(path)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
    result = check(Unfreezing)["restart"]
    assert result.status == "FAIL" and "optimizer state" in result.text, result


def test_checkpoints_only_where_the_script_writes_them():
    class AfterUpdates(Training):
        """Forgets half-collected gradients, but never saves while it collects any."""
        def save(self, path):
            if self.model[0].weight.grad is None:
                super().save(path)
    result = check(AfterUpdates)["restart"]
    assert result.status == "ok" and "after steps 3, 6 and 9" in result.text, result


def test_a_restart_that_ends_too_early():
    class Finished(OwnData):
        """Believes after a restart that its epoch is over."""
        def load(self, path):
            super().load(path)
            self.loader = iter([])
    text = twinrun.check(Finished, accumulate=3)["restart"].text
    assert "wrong length wherever you stop. Stopped after step 1, it makes 0 more steps instead of 11" in text, text


def test_a_schedule_that_goes_wrong_long_after_the_restart():
    restarted = set()

    class Later(Training):
        """From step 9 on the learning rate depends on something that isn't saved and can't be seen."""
        def update(self):
            super().update()
            if id(self) in restarted and self.schedule.last_epoch == 3:
                self.optimizer.param_groups[0]["lr"] = 0.02

        def load(self, path):
            super().load(path)
            restarted.add(id(self))
    text = check(Later)["restart"].text
    assert "Right after loading, every number I can see is the same, but at step 9 the learning rate" in text, text


def test_loss_on_one_batch():
    class Reports(Training):
        sign = 1

        def loss(self, x, y):
            self.last = super().loss(x, y)
            return self.sign * self.last

        def step(self, batch, i):
            super().step(batch, i)
            return self.last

    class Climbs(Reports):
        sign = -1
    assert check(Reports)["loss goes down"].status == "ok"
    result = check(Climbs)["loss goes down"]
    assert result.status == "note" and "the loss doesn't go down" in result.text, result


def test_weights_stored_in_16_bits():
    class Low(Training):
        def __init__(self, accumulate=3, lr=1e-5):
            super().__init__(accumulate)
            self.model.to(torch.bfloat16)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)

        def loss(self, x, y):
            return super().loss(x.bfloat16(), y.bfloat16())
    result = check(Low)["precision"]
    assert result.status == "note" and "are stored in bfloat16, and" in result.text and "exp_avg_sq" in result.text, result
    assert "are stored in" not in twinrun.check(lambda **kw: Low(lr=0.05, **kw), BATCHES, accumulate=3)["precision"].text

    class Averaged(Low):
        """The model learns fast enough, its average doesn't."""
        def __init__(self, accumulate=3):
            super().__init__(accumulate, lr=0.05)
            follow = torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
            self.average = torch.optim.swa_utils.AveragedModel(self.model, multi_avg_fn=follow)

        def update(self):
            super().update()
            self.average.update_parameters(self.model)
    assert "average.module.0.weight is stored in bfloat16" in check(Averaged)["precision"].text


def test_settings_and_dropout():
    class Looks(Training):
        dropout = 0.3

        def __init__(self, accumulate=3, look=False, forget=False):
            super().__init__(accumulate)
            self.look, self.forget = look, forget

        def step(self, batch, i):
            super().step(batch, i)
            if self.look:
                torch.rand(1)
            if self.look and i == 3:
                self.model.train(not self.forget)
    report = check(Looks, same=[{"look": True}, {"look": True, "forget": True}])
    ok, failed = [r for r in report.results if r.check == "same"]
    assert ok.status == "ok" and failed.status == "FAIL", report
    assert "after step 4 only one of the two runs is still in training mode (model.training)" in failed.text, report


def test_a_setting_that_make_refuses():
    class Refuses(Training):
        def __init__(self, accumulate=3):
            if accumulate == 1:
                raise ValueError("must be at least 2")
            super().__init__(accumulate)
    report = check(Refuses, same=[{"accumulate": 1}])
    assert "must be at least 2" in report["accumulation"].text and "must be at least 2" in report["same"].text, report
    assert "twinrun's fault" not in str(report)


def test_a_setting_that_changes_the_number_of_steps():
    class Short(OwnData):
        def __init__(self, accumulate=3, workers=0):
            super().__init__(accumulate)
            self.left = 12 - workers

        def next_batch(self):
            self.left -= 1
            if self.left < 0:
                raise StopIteration
            return super().next_batch()
    result = twinrun.check(Short, accumulate=3, same=[{"workers": 2}])["same"]
    assert result.status == "FAIL" and "makes 10 steps instead of 12" in result.text, result


class ForgetsAdam(Training):
    def load(self, path):
        super().load(path)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)


def test_a_loss_that_is_kept_is_no_weight():
    class KeepsLoss(ForgetsAdam):
        def loss(self, x, y):
            self.last = super().loss(x, y)
            return self.last
    text = check(KeepsLoss)["restart"].text
    assert "Not restored: optimizer state" in text and "The weights are off by up to" in text, text


def test_a_model_inside_another_object():
    class Outer:
        def __init__(self, accumulate=3):
            self.inner = ForgetsAdam(accumulate)
            self.step, self.save, self.load = self.inner.step, self.inner.save, self.inner.load
    report = check(Outer)
    assert [r.check for r in report.failed] == ["restart"] and "inner.optimizer.step" in report["restart"].text, report

    def hidden():
        training = Training()
        return SimpleNamespace(step=lambda batch, i: training.step(batch, i))
    report = check(hidden)
    assert not report.ok and "I can't find any weights" in report["weights move"].text, report


def test_weights_that_are_made_with_the_first_batch():
    class Lazy(ForgetsAdam):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.model[0] = torch.nn.LazyLinear(8)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)
    report = check(Lazy)
    assert [r.check for r in report.failed] == ["restart"] and "model.0.weight" not in report["weights move"].text, report


def test_a_model_that_make_did_not_build():
    training = Training()
    result = check(lambda accumulate=3: training)["same twice"]
    assert result.status == "FAIL" and "make() has to build everything anew" in result.text, result


def test_what_a_checkpoint_forgets_although_the_weights_come_out_right():
    class KeepsScore(Training):
        """Remembers its best loss, for example to stop in time, and how long its loss scale has gone well."""
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.best, self.scaler = math.inf, torch.amp.GradScaler("cpu", init_scale=1.0)

        def loss(self, x, y):
            loss = super().loss(x, y)
            self.best = min(self.best, loss.item())
            return self.scaler.scale(loss)

        def update(self):
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.schedule.step()
            self.optimizer.zero_grad()
    result = check(KeepsScore)["restart"]
    assert result.status == "note" and "loss scale (scaler._growth_tracker)" in result.text and "(best)" in result.text, result


def test_nothing_is_left_changed():
    class SwitchesOff(Training):
        def evaluate(self):
            torch.set_grad_enabled(False)                                      # and never on again
    before = torch.get_rng_state(), np.random.get_state()[1].tolist()
    report = check(SwitchesOff)
    assert "stops with an error" in report["evaluating"].text and report["accumulation"].status == "ok", report
    assert torch.is_grad_enabled() and not torch.are_deterministic_algorithms_enabled()
    assert before[0].equal(torch.get_rng_state()) and before[1] == np.random.get_state()[1].tolist()


def test_weights_that_change_their_role_on_the_way():
    class Freezes(Training):
        def step(self, batch, i):
            self.model[0].requires_grad_(i < 6)
            super().step(batch, i)

    class Prunes(Training):
        def step(self, batch, i):
            if i == 6:
                prune.l1_unstructured(self.model[0], "weight", 0.5)
            super().step(batch, i)
    report = check(Freezes)
    assert report["weights move"].status == report["restart"].status == "ok", report
    with pytest.raises(RuntimeError, match="replaces weights on the way .model.0.weight"):
        check(Prunes)


def test_complex_weights():
    class Waves(torch.nn.Module):
        def __init__(self, turn=0.0):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(6, 1, dtype=torch.cfloat) + turn * 1j)

        def forward(self, x):
            return (x.cfloat() @ self.w).abs()

    class Fourier(ForgetsAdam):
        def __init__(self, accumulate=3, turn=0.0):
            super().__init__(accumulate)
            self.model = Waves(turn)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)
    report = check(Fourier, same=[{"turn": 1.0}])
    assert [r.check for r in report.failed] == ["restart"] and "optimizer state" in report["restart"].text, report
    assert "already starts from other weights (model.w)" in report["same"].text, report


def test_a_setting_that_draws_a_random_number_before_the_model_is_built():
    class Draws(Training):
        def __init__(self, accumulate=3, option=False):
            if option:
                torch.rand(1)
            super().__init__(accumulate)
    report = check(Draws, same=[{"option": True}], different=[{"option": True}])
    assert report.ok and all("already starts from other weights" in report[c].text for c in ("same", "different")), report
