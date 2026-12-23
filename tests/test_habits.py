"""Habits of healthy scripts that are easily mistaken for a bug, and bugs that such a habit can hide."""
import copy
from collections import Counter
from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest
import torch
from test_loop import BATCHES, OwnData, Training, check
from torch.nn import functional

import twinrun
from twinrun.data import judge
from twinrun.state import as_array

X, Y = BATCHES[0]


# ------------------------------------------------------------------------------------------------- data after a restart
def test_which_data_come_after_a_restart():
    """Two passes over 24 examples in batches of 4, restarted after step 3."""
    def batches(numbers):
        return [tuple(x) for x in np.reshape(numbers, (-1, 4)).tolist()]

    def kind(whole, after):
        return judge(whole, {3: after[:9]}, {3: 4})[3][0]
    draw = np.random.default_rng(0)
    first, second, other = batches(np.arange(24)), batches(draw.permutation(24)), draw.permutation(24)
    whole = first + second
    assert kind(whole, whole) == "again"                                         # from the first batch on
    assert kind(whole, whole[4:]) == "ahead"                                     # without the fourth one
    assert kind(whole, batches(other) + first) == "twice"                        # a whole new pass, in a new order
    assert kind(whole, batches(other[other >= 12]) + first) == "order"           # what is left of this one, in a new order
    assert kind(batches(np.arange(48)), batches(np.arange(50, 86))) == "new"     # nobody knows
    many = (batches(draw.integers(24, size=84)) for _ in range(40))              # drawn with replacement, so there are no passes
    found = Counter(kind(x[:12], x[12:]) for x in many)
    assert found["again"] + found["ahead"] + found["twice"] < 2 and found["drawn"] > 25, found


def twice_the_same_row():
    x = torch.arange(48.0)[:, None].expand(48, 6) / 48
    x = torch.cat([x[:5], x[1:2], x[6:]])                                        # row 5 is a copy of row 1
    return [(b, b[:, :1]) for b in x.split(4)]


def texts():
    return [{"text": [f"text {4 * i + j}" for j in range(4)], "label": [1.0, 0.0, 0.0, 1.0]} for i in range(12)]


def padded(value=1):
    """Two passes over 24 texts of different length. The second one has them in another order, so they are padded further."""
    rows = [torch.arange(2, 5 + i % 6) + i for i in range(24)]
    fill = partial(torch.nn.utils.rnn.pad_sequence, batch_first=True)
    groups = [rows[i:i + 4] for i in range(0, 24, 4)] + [rows[i::6] for i in range(6)]
    return [{"ids": fill(g, padding_value=value), "attention_mask": (fill(g) > 0).long()} for g in groups]


@pytest.mark.parametrize("data", [twice_the_same_row, texts, padded])
@pytest.mark.parametrize("skips, status", [(0, "ok"), (1, "FAIL"), (None, "FAIL")])
def test_a_restart_with_data_of_any_kind(data, skips, status):
    class Reads(OwnData):
        def next_batch(self):
            self.used += 1
            return data()[(self.used - 1) % 12]

        def step(self, batch, i):
            numbers = batch["label"] if "label" in batch else batch["ids"].float().mean(1) if "ids" in batch else batch[1]
            y = torch.as_tensor(numbers).reshape(4, 1)
            super().step((y.expand(4, 6), y), i)

        def save(self, path):
            super().save(path)
            torch.save(self.used, path + ".used")

        def load(self, path):
            super().load(path)
            self.used = 0 if skips is None else torch.load(path + ".used") + skips
    result = twinrun.check(lambda: Reads(1))["restart"]
    assert result.status == status and ("wrong data" in result.text) == (status == "FAIL"), result


def test_batches_drawn_with_replacement():
    class Draws(OwnData):
        def next_batch(self):
            i = torch.randint(24, (4, 1)) / 24
            return i.expand(4, 6), i
        seeded = False
    result = twinrun.check(lambda: Draws(1))["restart"]
    assert result.status == "ok" and "drawn at random" in result.text, result


def test_one_big_batch_of_texts():
    class Tokens(Training):
        def loss(self, texts, y):
            return sum(super(Tokens, self).loss(x[None, :6], v[None]) for x, v in zip(texts, y)) / len(texts)

    def data(kind):
        return [(kind([torch.ones(6 + (i + j) % 3) * (i + j) / 9 for j in range(4)]), Y) for i in range(12)]
    assert twinrun.check(Tokens, data(list), accumulate=3)["accumulation"].status == "ok"

    class TimeFirst(Training):
        def loss(self, x, y):
            return super().loss(x.transpose(0, 1).reshape(-1, 6), y)
    result = twinrun.check(TimeFirst, [(x.view(4, 2, 3).transpose(0, 1), y) for x, y in BATCHES], accumulate=3)["accumulation"]
    assert result.status != "ok" and "merge=your_function" in result.text, result


def test_an_iterator_that_the_first_run_uses_up():
    batches = iter(BATCHES)

    class Once(Training):
        def next_batch(self):
            return next(batches)
    result = twinrun.check(Once)["same twice"]
    assert result.status == "FAIL" and "makes 0 steps instead of 12" in result.text and "iterator" in result.text, result


# ------------------------------------------------------------------------------------------------------------ gradients
def test_gradients_set_to_zero_for_layers_that_have_a_break():
    class TwoHeads(Training):
        def __init__(self):
            super().__init__(1)
            self.heads = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(2))
            self.optimizer = torch.optim.AdamW([*self.model.parameters(), *self.heads.parameters()], lr=0.01)

        def step(self, batch, i):
            self.optimizer.zero_grad(set_to_none=False)                          # the other head goes on moving by its memory
            self.heads[i % 2](self.model(batch[0])).sub(batch[1]).square().mean().backward()
            self.optimizer.step()
    assert twinrun.check(TwoHeads, BATCHES)["old gradients"].status == "ok"


def test_an_epoch_that_ends_between_two_updates():
    class ShortEpochs(Training):
        clears = True

        def step(self, batch, i):
            self.loss(*batch).backward()
            if (i % 10 + 1) % 4 == 0 or i % 10 == 9:
                self.optimizer.step()
                if self.clears:
                    self.optimizer.zero_grad()

    class NeverClears(ShortEpochs):
        clears = False
    data = BATCHES + BATCHES[:8]
    assert twinrun.check(ShortEpochs, data, accumulate=4)["old gradients"].status == "ok"
    report = twinrun.check(NeverClears, data, accumulate=4)
    assert report["old gradients"].status == "FAIL", report
    assert report.later == ["restart", "batch order", "accumulation", "broken batch", "running longer"]
    assert "Fix this first, then I can test restart, batch order" in " ".join(str(report).split())


# --------------------------------------------------------------------------------------------- random numbers and dropout
class Functional(Training):
    """Dropout without a layer for it."""
    def loss(self, x, y):
        return super().loss(functional.dropout(x, 0.3, self.model.training), y)


class SeedInEveryStep(Functional):
    def step(self, batch, i):
        torch.manual_seed(1337 + i)
        super().step(batch, i)


class KeepsShare(Training):
    """A layer that is told how much to keep."""
    class Drop(torch.nn.Module):
        keep_prob = 0.7

        def __init__(self):
            super().__init__()
            self.keep_prob = 0.7

        def forward(self, x):
            return x * (torch.rand_like(x) < self.keep_prob) / self.keep_prob if self.training else x

    def __init__(self, accumulate=3):
        super().__init__(accumulate)
        self.model.insert(0, self.Drop())


@pytest.mark.parametrize("kind", [Functional, SeedInEveryStep, KeepsShare])
def test_dropout_of_any_kind(kind):
    class NotDivided(kind):
        def loss(self, x, y):
            return super().loss(x, y) * self.k

        def evaluate(self):
            with torch.no_grad():
                return self.loss(X, Y).item()                                    # model.eval() is missing
    assert check(kind)["accumulation"].status == "ok"
    report = check(NotDivided)
    assert "3 times too big" in report["accumulation"].text and "Dropout is still on" in report["evaluating"].text, report


def test_noise_that_depends_on_the_number_of_the_batch():
    class Noise(Training):
        def step(self, batch, i):
            noise = torch.randn(4, 6, generator=torch.Generator().manual_seed(i))
            loss = self.loss(batch[0] + noise, batch[1])
            loss.backward()
            if (i + 1) % self.k == 0:
                self.update()
            return loss
    report = check(Noise)
    assert report.ok and "depends on its place" in report["batch order"].text and report["accumulation"].status == "skip", report


# ----------------------------------------------------------------------------------------------------------- evaluating
class Evaluates(Training):
    dropout = 0.3

    def __init__(self, accumulate=1):
        super().__init__(accumulate)
        self.best, self.lowest = None, np.inf

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        loss = self.loss(X, Y).item()
        self.model.train()
        if loss < self.lowest:
            self.lowest, self.best = loss, copy.deepcopy(self.model)
        return loss


def test_evaluating_that_keeps_the_best_model():
    report = twinrun.check(Evaluates, BATCHES, skip="restart")
    assert report.ok and report["weights move"].status == report["evaluating"].status == "ok", report


def test_evaluating_that_does_two_things_wrong():
    """It draws from the random numbers that shuffle the data, which is harmless, and forgets to switch back to training."""
    class Draws(Evaluates):
        switches_back = True

        def next_batch(self):
            i = torch.randperm(12)[0]
            return BATCHES[i]

        def evaluate(self):
            torch.rand(1)
            loss = super().evaluate()
            self.model.train(self.switches_back)
            return loss

    class Forgets(Draws):
        switches_back = False
    result = twinrun.check(Draws)["evaluating"]
    assert result.status == "note" and "With the same data it changes nothing" in result.text, result
    result = twinrun.check(Forgets)["evaluating"]
    assert result.status == "FAIL" and "training mode (model.training)" in result.text, result


def test_evaluating_that_uses_up_the_data():
    class Reads(Training):
        def __init__(self, accumulate=1):
            super().__init__(accumulate)
            self.start_over()

        def start_over(self):
            self.data = iter(BATCHES * 3)

        def next_batch(self):
            return next(self.data)

    class Takes(Reads):
        evaluate = Reads.next_batch

    class StartsOver(Reads):
        evaluate = Reads.start_over
    result = twinrun.check(Takes)["evaluating"]
    assert result.status == "FAIL" and "goes on with the batch of step 4 instead of step 3" in result.text, result
    result = twinrun.check(StartsOver)["evaluating"]
    assert result.status == "FAIL" and "starts over with its first batch" in result.text, result


def test_evaluating_that_shares_a_generator():
    class Shares(Training):
        def __init__(self, accumulate=1):
            super().__init__(accumulate)
            self.random = np.random.default_rng(0)

        def next_batch(self):
            return BATCHES[self.random.integers(12)]
        evaluate = next_batch
    result = twinrun.check(Shares, skip="restart")["evaluating"]
    assert result.status == "note" and "because both use the same random." in result.text, result


def test_evaluating_that_says_nothing():
    class Silent(Evaluates):
        def evaluate(self):
            super().evaluate()
    assert "I can't tell if dropout is off" in twinrun.check(Silent, BATCHES)["evaluating"].text


# --------------------------------------------------------------------------------------------- what a training holds
def test_inputs_with_gradients_that_are_kept():
    class Adversarial(Training):
        def loss(self, x, y):
            self.delta = torch.zeros_like(x, requires_grad=True)
            grad, = torch.autograd.grad(super().loss(x + self.delta, y), self.delta)
            self.delta = (0.1 * grad.sign()).requires_grad_()
            return super().loss(x + self.delta, y)
    report = check(Adversarial)
    assert report.ok and report["weights move"].status == report["accumulation"].status == "ok", report


def test_a_module_that_trains_itself():
    class Itself(torch.nn.Module):
        def __init__(self, accumulate=3):
            super().__init__()
            self.net, self.k = torch.nn.Linear(6, 1), accumulate
            self.optimizer = torch.optim.SGD(self.parameters(), lr=0.05)

        def loss(self, x, y):
            return (self.net(functional.dropout(x, 0.3, self.training)) - y).square().mean() / self.k

        def step(self, batch, i):
            self.loss(*batch).backward()
            if (i + 1) % self.k == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()

    class NotDivided(Itself):
        def loss(self, x, y):
            return super().loss(x, y) * self.k
    assert check(Itself).ok
    assert "3 times too big" in check(NotDivided)["accumulation"].text


def test_a_training_that_shows_what_it_holds_with_a_method():
    class Shows:
        kind = Training

        def __init__(self, accumulate=3):
            training = self.kind(accumulate)                                    # and no attribute for it
            self.step, self.state = training.step, training.parts

    class NeverClears(Training):
        def update(self):
            self.optimizer.step()

    class Leaves(Shows):
        kind = NeverClears
    report = check(Shows)
    assert report.ok and report["old gradients"].status == report["accumulation"].status == "ok", report
    assert "zero_grad() missing" in check(Leaves)["old gradients"].text


@pytest.mark.parametrize("layers", [(3,), (0, 3)])
def test_weights_that_are_made_with_the_first_batch(layers):
    class Lazy(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            for i in layers:
                self.model[i] = torch.nn.LazyLinear(self.model[i].out_features)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
            self.schedule = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1.0, 0.1, total_iters=4)

    class ClipsEveryBatch(Lazy):
        def step(self, batch, i):
            super().step(batch, i)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.01)

    class NeverClears(Lazy):
        def update(self):
            self.optimizer.step()
    report = check(Lazy, skip="restart")
    assert report.ok and report["batch order"].status == report["accumulation"].status == "ok", report
    assert check(ClipsEveryBatch, skip="restart")["batch order"].status == "FAIL"
    assert check(NeverClears)["old gradients"].status == "FAIL"


def test_a_running_number_that_is_called_an_average():
    class Logs(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.output_avg = torch.zeros(1)                                    # as long as the last bias, and only for the log

        def loss(self, x, y):
            self.output_avg.lerp_(self.model(x).detach().mean(0), 0.1)
            return super().loss(x, y)
    report = check(Logs)
    assert report.ok and report["accumulation"].status == "ok" and "other state (output_avg)" in report["restart"].text, report


def test_sixteen_bits_and_a_small_learning_rate():
    class Autocast(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate, lr=2e-5)

        def loss(self, x, y):
            with torch.autocast("cpu", torch.bfloat16):
                out = self.model(x)
            return (out.float() - y).square().mean() / self.k

    class ClipsEveryBatch(Autocast):
        def step(self, batch, i):
            super().step(batch, i)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.01)
    report = check(Autocast)
    assert report.ok and report["batch order"].status == report["accumulation"].status == "ok", report
    assert check(ClipsEveryBatch)["batch order"].status == "FAIL"


def test_a_table_that_gets_longer():
    class Rotary(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table(6)

        def table(self, n):
            self.register_buffer("cos", torch.arange(n).cos(), persistent=False)

        def forward(self, x):
            if x.shape[-1] > len(self.cos):
                self.table(x.shape[-1])
            return x[..., :6] * self.cos[:6]

    class Longer(Training):
        def __init__(self, accumulate=3):
            super().__init__(accumulate)
            self.model.insert(0, Rotary())

        def evaluate(self):
            self.model(torch.ones(1, 40))
    data = [(functional.pad(x, (0, i % 5)), y) for i, (x, y) in enumerate(BATCHES)]
    report = twinrun.check(Longer, data, accumulate=3)
    assert report.ok and report["restart"].status == report["evaluating"].status == "ok", report


def test_large_data_kept_in_memory_only_once():
    x = torch.randn(3_000_000)
    first, again = as_array(x), as_array(x.clone())
    x[1] = 0
    assert first is again and as_array(x) is not first and first[1] != 0


# --------------------------------------------------------------------------------------------------- how check() is called
def test_the_name_of_a_check():
    assert "restart" not in [r.check for r in check(Training, skip="restart").results]
    with pytest.raises(ValueError, match="'brokenbatch' isn't one of them: same twice, weights move"):
        check(Training, skip=["brokenbatch"])


def test_batches_of_any_kind():
    def endless():
        while True:
            yield from BATCHES
    for batches in endless(), torch.utils.data.DataLoader(BATCHES, batch_size=None):
        assert twinrun.check(lambda: Training(1), batches, skip="restart").ok


def test_more_batches_per_update_than_make_expects():
    assert check(lambda accumulate=1: Training(accumulate))["accumulation"].status == "ok"


def test_a_step_that_wants_two_arguments():
    class Pair(Training):
        def step(self, x, y):
            self.loss(x, y).backward()
    with pytest.raises(RuntimeError, match="step\\(\\) gets one whole batch and, as its second argument, the number of the step"):
        check(Pair)


def test_a_training_with_slots():
    @dataclass(slots=True)
    class Slots:
        model: torch.nn.Module
        optimizer: torch.optim.Optimizer

        def step(self, batch):
            self.optimizer.zero_grad()
            ((self.model(batch[0]) - batch[1]) ** 2).mean().backward()
            self.optimizer.step()

    def make():
        model = torch.nn.Linear(6, 1)
        return Slots(model, torch.optim.SGD(model.parameters(), lr=0.1))
    assert twinrun.check(make, BATCHES)["weights move"].status == "ok"


# --------------------------------------------------------------------------------------------------------- broken batches
def test_nan_that_only_some_weights_survive():
    class Signs(torch.optim.SGD):
        def step(self):
            for p in self.param_groups[0]["params"]:
                p.data -= 0.01 * p.grad.sign().nan_to_num()

    class Mixed(Training):
        def update(self):
            weights = [p for p in self.model.parameters() if p.ndim > 1], [p for p in self.model.parameters() if p.ndim < 2]
            for kind, params in zip((torch.optim.SGD, Signs), weights):
                kind(params, lr=0.01).step()
            self.optimizer.zero_grad()
    result = check(Mixed)["broken batch"]
    assert result.status == "ok" and "you would notice" in result.text, result


def test_evaluating_an_average_that_gets_new_batch_norm_numbers_every_time():
    """torch.optim.swa_utils.update_bn before every evaluation: the numbers change, but always to the same ones."""
    class Averaged(Training):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.BatchNorm1d(8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.05)
            self.average = torch.optim.swa_utils.AveragedModel(self.model)

        def step(self, batch, i):
            super().step(batch, i)
            if i > 8:                                  # with every batch, so also between two updates of the weights
                self.average.update_parameters(self.model)

        def evaluate(self):
            torch.optim.swa_utils.update_bn([x for x, _ in BATCHES], self.average)
            with torch.no_grad():
                return self.average.eval()(BATCHES[0][0]).mean()

    class InTrainingMode(Averaged):
        def evaluate(self):
            with torch.no_grad():
                return self.average.train()(BATCHES[0][0]).mean()
    report = check(Averaged)
    assert report["old gradients"].status == report["evaluating"].status == "ok", report
    assert check(InTrainingMode)["evaluating"].status == "FAIL"


def test_weights_that_nobody_meant_to_freeze_are_named():
    class Lora(Training):
        def __init__(self):
            super().__init__()
            self.small = torch.nn.Parameter(torch.ones(1, 6) * 0.1)
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.optimizer = torch.optim.SGD([self.small], lr=0.05)

        def step(self, batch):
            self.optimizer.zero_grad()
            loss = ((self.model(batch[0] + self.small) - batch[1]) ** 2).mean()
            loss.backward()
            self.optimizer.step()
            return loss
    result = twinrun.check(Lora, BATCHES)["weights move"]
    assert result.status == "ok" and "stay as they are (model." in result.text, result.text


def test_a_setting_that_only_adds_an_average():
    class WithAverage(Training):
        def __init__(self, average=False, swap=False):
            super().__init__()
            self.average, self.swap = torch.optim.swa_utils.AveragedModel(self.model) if average else None, swap

        def step(self, batch, i):
            loss = super().step(batch, i)
            if self.average:
                self.average.update_parameters(self.model)
                if self.swap:                          # and here it is used where the weights should be
                    self.model.load_state_dict(self.average.module.state_dict())
            return loss

    report = check(WithAverage, same=[{"average": True}, {"average": True, "swap": True}])
    assert [r.status for r in report.results if r.check == "same"] == ["ok", "FAIL"], report
