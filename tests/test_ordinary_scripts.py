"""What ordinary scripts do, and rarer mistakes. An earlier version of twinrun got each of these wrong."""
import subprocess
import sys
from collections import UserDict

import numpy as np
import pytest
import torch
from test_loop import BATCHES, Scored, Training, WithAverage, check
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

import twinrun


# --------------------------------------------------------------------------------------------------------------- data
class OwnBatches(Training):
    """Goes through BATCHES in the order of `orders`, epoch by epoch."""
    orders = [0, 1, 2, 3], [2, 0, 3, 1], [1, 3, 0, 2]

    def __init__(self, accumulate=1):
        super().__init__(accumulate)
        self.batches = (BATCHES[i] for order in self.orders for i in order)

    def next_batch(self):
        return next(self.batches)


def test_only_the_later_epochs_are_the_same():
    class NotAgain(OwnBatches):
        orders = [0, 1, 2, 3], [2, 0, 3, 1], [2, 0, 3, 1]
    assert twinrun.check(OwnBatches)["data order"].status == "ok"
    result = twinrun.check(NotAgain)["data order"]
    assert result.status == "note" and "The last 4 batches already came 4 steps earlier" in result.text, result


class Shuffles(Training):
    """Two epochs of 6 batches, and a checkpoint only where one ends."""
    def __init__(self, accumulate=1):
        torch.manual_seed(1337)
        super().__init__(accumulate)
        self.loader, self.used = self.data(), 0
        self.batches = (x for _ in range(3) for x in self.loader)

    def data(self):
        return DataLoader(torch.arange(24.0).reshape(24, 1) / 24, batch_size=4, shuffle=True)

    def next_batch(self):
        self.used += 1
        x = next(self.batches)
        return x + 0.1 * torch.randn(4, 6), x                                  # with random changes, as for images

    def save(self, path):
        if self.used % 6 == 0:
            super().save(path)


@pytest.mark.parametrize("wrong", [False, True])
def test_a_restart_that_skips_too_much(wrong):
    class Epochs(Training):
        epoch, used = 0, 6

        def next_batch(self):
            if self.used == 6:
                self.epoch, self.used = self.epoch + 1, 0
            order = torch.randperm(6, generator=torch.Generator().manual_seed(self.epoch))
            self.used += 1
            return BATCHES[order[self.used - 1]]

        def save(self, path):
            super().save(path)
            torch.save((self.epoch, self.used), path + ".place")

        def load(self, path):
            super().load(path)
            self.epoch, self.used = torch.load(path + ".place")
            self.used = min(self.used + wrong, 6)                               # one batch too many
    result = twinrun.check(lambda: Epochs(1), steps=16)["restart"]
    assert result.status == ("FAIL" if wrong else "ok"), result
    assert not wrong or "so the batch in between is never used" in result.text, result


def test_a_seed_at_the_top_and_a_checkpoint_after_every_epoch():
    result = twinrun.check(Shuffles)["restart"]
    assert result.status == "note" and "All random numbers start from the same seed again" in result.text, result
    assert "that does little harm" in result.text


def test_a_data_loader_from_outside_with_its_own_generator():
    loader = DataLoader(torch.arange(24.0).reshape(24, 1) / 24, batch_size=4, shuffle=True, generator=torch.Generator())

    class Outside(Shuffles):
        def data(self):
            return loader
    result = twinrun.check(Outside)["same twice"]
    assert result.status == "FAIL" and "They don't get the same data from step 1 on" in result.text, result


@pytest.mark.parametrize("divided", [True, False])
def test_batches_with_a_dict_type_of_their_own(divided):
    class Encoding(UserDict):                                                  # as Hugging Face tokenizers and collators make them
        def to(self, device):
            return self

    class Classifier(Training):
        def step(self, batch, i):
            batch = batch.to("cpu")
            super().step((batch["x"], batch["y"]), i)

        def loss(self, x, y):
            return super().loss(x, y) * (1 if divided else self.k)
    report = twinrun.check(Classifier, [Encoding(x=x, y=y) for x, y in BATCHES], accumulate=3)
    assert report["accumulation"].status == ("ok" if divided else "FAIL"), report
    assert "throws away the 2 good ones" in report["broken batch"].text, report


def test_a_list_of_data_that_just_ends():
    class Ends(Training):
        used = 0

        def next_batch(self):
            self.used += 1
            return BATCHES[self.used - 1]
    assert "Training longer than planned works" in twinrun.check(lambda: Ends(1))["running longer"].text


# ---------------------------------------------------------------------------------------------------------- gradients
class TwoOptimizers(Training):
    """The first layer has an optimizer of its own, which is stepped and cleared where `turn` says so."""
    turn, clip = staticmethod(lambda step: step >= 5), False

    def __init__(self, accumulate=1):
        super().__init__(accumulate)
        self.optimizer = torch.optim.SGD(self.model[3].parameters(), lr=0.05)
        self.other = torch.optim.SGD(self.model[0].parameters(), lr=0.05)

    def step(self, batch, i):
        self.loss(*batch).backward()
        if self.clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
        for optimizer in [self.optimizer] + [self.other] * self.turn(i + 1):
            optimizer.step()
            optimizer.zero_grad()
    parts, load = (lambda self: {"model": self.model}), (lambda self, path: self.model.load_state_dict(torch.load(path)["model"]))


@pytest.mark.parametrize("turn, clip, status, said", [
    (lambda step: step >= 5, False, "FAIL", "only train from step 5 on, but the gradients of all steps before that"),
    (lambda step: False, True, "note", "are never used and never cleared, so they pile up"),
    (lambda step: False, False, "ok", ""), (lambda step: True, True, "ok", ""),
    (lambda step: step % 3 == 0, False, "note", "right if they are meant to be updated less often")])
def test_gradients_of_weights_that_an_update_leaves_alone(turn, clip, status, said):
    report = twinrun.check(type("Case", (TwoOptimizers,), {"turn": staticmethod(turn), "clip": clip}), BATCHES)
    result = report["old gradients"]
    assert result.status == status and said in result.text, report
    if "less often" in said:
        assert "Not restored: accumulated gradients (model.0.weight.grad" in report["restart"].text, report


def test_gradient_checkpointing_that_draws_dropout_anew():
    class Checkpoints(Training):
        dropout = 0.3

        def __init__(self, accumulate=3, saves=None):
            super().__init__(accumulate)
            self.saves = saves

        def loss(self, x, y):
            if self.saves is None:
                return super().loss(x, y)
            out = checkpoint(self.model, x, use_reentrant=False, preserve_rng_state=self.saves)
            return ((out - y) ** 2).mean() / self.k

        def step(self, batch, i):
            loss = self.loss(*batch)
            loss.backward()
            if (i + 1) % self.k == 0:
                self.update()
            return loss
    good, bad = [r for r in check(Checkpoints, same=[{"saves": True}, {"saves": False}]).results if r.check == "same"]
    assert good.status == "ok" and bad.status == "FAIL" and "without preserve_rng_state" in bad.text, (good, bad)


def test_nan_that_only_the_gradients_bring_in():
    class FollowsGradients(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.model.register_buffer("size", torch.zeros(()))

        def update(self):
            size = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.model.size.lerp_(size, 0.1)
            if size.isfinite():
                self.optimizer.step()
            self.optimizer.zero_grad()
    result = check(FollowsGradients)["broken batch"]
    assert result.status == "FAIL" and "NaN stays in model.size for good" in result.text, result


# ------------------------------------------------------------------------------------------ optimizers and evaluation
def test_a_learning_rate_that_falls_below_zero():
    class Falls(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: 1 - step / 4)
    result = check(Falls)["running longer"]
    assert result.status == "FAIL" and "the learning rate falls below zero" in result.text, result


def test_an_optimizer_around_another_one():
    class Around:
        """As sharpness-aware or lookahead optimizers: its own state is empty, and it forgets about the inner one."""
        def __init__(self, inner):
            self.inner, self.param_groups, self.state = inner, inner.param_groups, {}
            self.step, self.zero_grad = inner.step, inner.zero_grad

        def state_dict(self):
            return {}

        def load_state_dict(self, state):
            pass

    class Wrapped(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.optimizer = Around(torch.optim.AdamW(self.model.parameters(), lr=0.01))

        def update(self):
            self.optimizer.step()
            self.optimizer.zero_grad()
    result = check(Wrapped)["restart"]
    assert result.status == "FAIL" and "optimizer state (optimizer.inner." in result.text, result


def test_layers_that_a_restart_freezes_again():
    class FreezesAgain(Training):
        def load(self, path):
            super().load(path)
            self.model[0].requires_grad_(False)
    text = check(FreezesAgain)["restart"].text
    assert "Not trained any more: model.0.weight and model.0.bias" in text and "something I can't see" not in text, text


def test_an_average_that_stays_in_the_model_after_evaluating():
    class NotSwappedBack(WithAverage):
        def evaluate(self):
            self.model.load_state_dict(self.ema.state_dict())
    result = check(NotSwappedBack)["evaluating"]
    assert result.status == "FAIL" and "Evaluating" in result.text and "changes" in result.text, result


@pytest.mark.parametrize("name", ["loss", "sentiment_loss", "centimeter_error"])
def test_scores_of_any_name(name):
    class Named(Scored):
        off = False

        def evaluate(self):
            return {name: super().evaluate()["loss"]}
    assert "Dropout is still on" in check(Named)["evaluating"].text


# --------------------------------------------------------------------------------------- what twinrun sees and says
def test_tensors_of_any_layout():
    class Graph(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.links, self.shape = torch.eye(6).to_sparse_csr(), torch.empty(3, device="meta")
            self.pieces = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
            self.small = torch.quantize_per_tensor(torch.ones(3), 0.1, 0, torch.qint8)
    assert check(Graph).ok


@pytest.mark.parametrize("generator", [torch.Generator, np.random.default_rng])
def test_random_numbers_that_a_checkpoint_forgets(generator):
    class Noisy(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.noise = generator()
            if generator is not torch.Generator:
                self.noise = generator(0)

        def loss(self, x, y):
            noise = torch.randn(x.shape, generator=self.noise) if generator is torch.Generator else \
                torch.from_numpy(self.noise.normal(size=x.shape)).float()
            return super().loss(x + 0.3 * noise, y)
    result = check(Noisy)["restart"]
    assert result.status == "FAIL" and "random numbers (noise)" in result.text, result


def test_weights_that_two_modules_share_are_listed_once():
    class Shares(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.modules = torch.nn.ModuleDict({"front": self.model[0], "back": self.model[3]})
            self.optimizer = torch.optim.SGD(self.model[3].parameters(), lr=0.05)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)
    text = check(Shares)["weights move"].text
    assert "2 of 4 weight tensors never change: model.0.weight and model.0.bias" in text, text


def test_errors_in_the_users_own_methods():
    class CantLoad(Training):
        def load(self, path):
            super().load(path + ".pt")
    report = check(CantLoad)
    with pytest.raises(AssertionError, match="Restarting from the checkpoint of step 1 stops with an error"):
        report.raise_if_failed()
    with pytest.raises(KeyError, match="same twice"):                          # it says which checks there are
        report["evaluating"]

    class CantStep(Training):
        def loss(self, x, y):
            return super().loss(x[:, 1:], y)
    with pytest.raises(RuntimeError, match=r"stops by itself, before any test: .*\(test_\w+\.py:\d+\)"):
        check(CantStep)


def test_the_report():
    report = check(Training, different=[{"lr": 0.01}, {"lr": 0.02}])
    assert report["different"].status == "FAIL" and "no effect at all" in report["different"].text            # the worst of two
    assert "1 problem found" in str(report) and "Not tested here: loss goes down and evaluating." in str(report)


def test_the_number_of_a_batch_with_a_default():
    class Counts(Training):
        def step(self, batch, i=0):
            super().step(batch, i)
    report = check(Counts)
    assert report.ok and report["accumulation"].status == "ok", report


def test_what_the_command_says():
    run = subprocess.run([sys.executable, "-m", "twinrun", "--help"], capture_output=True, text=True)
    assert run.returncode == 0 and "twinrun.check()" in run.stdout, run
