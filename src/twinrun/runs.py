"""Running one training several times, each time a little differently, and measuring how far apart two runs end up."""
from __future__ import annotations

import copy
import inspect
import logging
import math
import os
import random
import re
import sys
import traceback
from collections import UserDict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .data import columns, fed_with, one_per_entry
from .state import (
    Item,
    as_array,
    in_training,
    keras_models,
    modules,
    nudge,
    other_random_numbers,
    reseed,
    rounding,
    snapshot,
    torch_weights,
    users_objects,
    wipe,
)

ACCUMULATE_NAMES = ("accumulate", "accumulation", "accumulation_steps", "accum_steps", "accum_freq", "grad_accum",
                    "grad_accum_steps", "gradient_accumulation_steps", "gradient_accumulation_iters", "accumulate_grad_batches")


class Skip(Exception):
    """A check that can't be done on this training. The message says what would make it possible; no message, no line in
    the report."""


@dataclass(frozen=True)
class Plan:
    """One way of running the training. The default is the plain run: every batch once, in order, no restart."""
    load: tuple | None = None                    # continue from this checkpoint: (folder, step)
    save: str | None = None                      # write a checkpoint into this folder after every step
    stop: int | None = None                      # end the run after this step
    evaluate: bool = False                       # call evaluate() after every step, beginning with the second update ...
    apart: bool = False                          # ... with random numbers of its own
    clear: str = ""                              # set gradients to zero after an update: "used" ones, whose weight it changed, or
                                                 # "all". Or have no gradient there at all: "gone"
    batches: list | None = None                  # other data than usual, ...
    joined: int = 1                              # ... each of them made of so many batches
    order: tuple | None = None                   # which batch is used at each step
    bad: int | None = None                       # the batch at this step is broken ...
    bad_value: float = math.nan                  # ... its gradients are multiplied by this
    bad_inputs: bool = True                      # ... and its inputs as well, if it is NaN
    change: dict = field(default_factory=dict)   # settings passed to make()
    nudge: float = 0.0                           # start from weights moved by this much, relative to their size
    dropout: bool = True
    hold: frozenset = frozenset()                # modules with one of these buffers behave as in evaluation
    noise: bool = False                          # other random numbers during the steps
    random: tuple | None = None                  # what `random_state` said at this point of an uninterrupted run
    wipe: frozenset = frozenset()                # arrays that are set to zero after every step
    gradients: bool = False                      # keep the gradients as they are before clipping and the optimizer
    own: bool = False                            # leave a trainer's settings for evaluating and saving as they are

    @property
    def first(self):
        return self.load[1] if self.load else 0


@dataclass
class Trace:
    """What was seen: the state before the first step, after each step, and right after loading a checkpoint."""
    first: int
    start: dict[str, Item] = field(default_factory=dict)
    after: list[dict[str, Item]] = field(default_factory=list)
    losses: list = field(default_factory=list)   # what step() returned, if that is a number
    scores: list = field(default_factory=list)   # what evaluate() returned for the trained model, see `ask`, and ...
    touched: dict = field(default_factory=dict)  # ... what it left different, and ...
    anew: set = field(default_factory=set)       # ... which buffers and averages it left the same when it was called again
    collected: dict = field(default_factory=dict)      # gradients added up so far, by weight, and ...
    gradients: list[dict] = field(default_factory=list)      # ... what they were at the end of each step
    random: list = field(default_factory=list)   # the state of the random numbers before each batch the training gets for itself
    error: str | None = None
    cause: Exception | None = None
    ours: bool = False                           # the error comes from a line of twinrun
    eps: float = 2.0 ** -23                      # one rounding step in the coarsest numbers the model computes with

    def at(self, step: int) -> dict[str, Item]:
        """The state after `step` steps, counted from the beginning of the training."""
        return self.start if step == self.first else self.after[step - self.first - 1]

    @property
    def last(self) -> int:
        return self.first + len(self.after)

    def add(self, state):
        """The state after one more step. Weights that are only made with the first batch count from there."""
        for q, v in state.items():
            if v.kind == "weights":
                self.start.setdefault(q, v)
        self.after.append(state)

    def failed(self, e: Exception):
        """A loud failure, the opposite of what we look for. Where it happened: the last line of the user's own code."""
        frames, here, library = traceback.extract_tb(e.__traceback__), os.path.dirname(__file__), os.path.dirname(os.__file__)
        where, self.ours = frames[-1], os.path.dirname(frames[-1].filename) == here
        if not self.ours:
            where = next((f for f in reversed(frames) if not re.search("(site|dist)-packages", f.filename)
                          and not f.filename.startswith(library) and os.path.dirname(f.filename) != here), where)
        text = f"{type(e).__name__}: {e}".split("\n")[0]
        text = text if len(text) <= 200 else text[:200].rsplit(" ", 1)[0] + " ..."
        ours = ", which is twinrun's own code" * self.ours
        self.error, self.cause = f"{text} ({os.path.basename(where.filename)}:{where.lineno}{ours})", e


class Loop:
    """A training that is driven step by step: an object with step(batch) and, for restarts, save(path) and load(path).
    Its data are the given batches or, if there are none, what its own next_batch() returns."""

    cannot = ()                                         # checks that this kind of training can't have
    inside = ""                                         # what to say about checkpoints in the middle of an update
    ends = ()                                           # steps after which an epoch ends, if that is known
    starts_over = ""                                    # what to say if its data start over in the middle of an epoch
    saving = frozenset()                                # settings that `Plan.own` is about
    log_hides_nan = False
    workers = None                                      # how many processes load its data, if that is known
    replays = True                                      # recorded batches can take the place of its own data
    indexed = False                                     # step() gets the number of the batch as well

    def __init__(self, make, batches=None, accumulate=1, merge=None, steps=12):
        self.make, self.batches, self.merge = make, batches, merge or merge_batches
        self.own_data, self.steps = batches is None, steps
        self.accumulate = self.window = accumulate      # batches per update, and steps seen here per update
        name = accumulate_name(make)
        self.given = {name: accumulate} if name and accumulate > 1 else {}

    def fresh(self, plan):
        # A new process starts from other random numbers, so whatever the checkpoint forgets stays visible.
        new_process(7919 if plan.load else 0)
        training = self.make(**{**self.given, **plan.change})
        keras = sys.modules.get("keras")
        if keras is not None and isinstance(training, keras.Model):
            training = KerasSteps(training)
        if not callable(getattr(training, "step", None)):
            raise TypeError(f"make() returned {type(training).__name__}, which has no step(batch) method")
        return training

    def run(self, plan=Plan()) -> Trace:
        trace = Trace(plan.first)
        try:
            training = self.fresh(plan)
        except Exception as e:
            if not plan.change:
                raise
            trace.failed(e)
            return trace
        own = self.own_data and plan.batches is None and plan.order is None          # and not what it got in an earlier run
        batches = [] if own and self.batches is None else plan.batches if plan.batches is not None else self.batches
        order = plan.order or range(self.steps if own else len(batches))
        self.indexed, late = _takes_index(training.step), 2 * self.window if len(order) > 2 * self.window else 0
        if plan.save is not None:
            os.makedirs(plan.save, exist_ok=True)
        try:
            if plan.load:
                training.load(f"{plan.load[0]}/step-{plan.load[1]}")
            prepare(training, plan, trace)
            trace.start = snapshot(training)
            if plan.random:
                set_random_state(plan.random)
            for i in range(plan.first, plan.stop or len(order)):
                batch, scope = None if own else copied(batches[order[i]]), _nothing()
                if self.own_data:
                    trace.random += [random_state()] if plan.save else []
                    try:                                                    # it may count epochs as well, so it is always called
                        drawn = [training.next_batch() for _ in range(plan.joined)]
                        batch = drawn[0] if own else batch
                    except StopIteration:
                        if own:
                            break
                    except Exception:
                        if own:                                             # otherwise its data aren't needed here
                            raise
                if own and self.batches is None:                            # for the checks that need them in another order
                    batches.append(copied(batch))
                fed = fed_with(batch, plan)
                # The same batch meets the same random numbers. Only the first step has its own, for weights that are made there.
                seed = int(fed["data"].value[0]) + 1000 * plan.noise if i else 1
                if plan.bad == i:
                    batch, scope = broken(training, batch, plan)
                with random_numbers(seed), scope, watch_precision(trace), used_up(training, plan), no_dropout(plan):
                    reseed(training, seed)
                    loss = as_array(training.step(batch, i) if self.indexed else training.step(batch))
                trace.losses.append(float(loss.ravel()[0]) if loss is not None and loss.size == 1 else None)
                trace.gradients.append(dict(trace.collected))
                if plan.nudge and i == plan.first and not any(v.kind == "weights" for v in trace.start.values()):
                    nudge(training, plan.nudge)                             # there were no weights before this batch
                state = snapshot(training, trace.start)
                if plan.clear and updated(trace.at(i), state):
                    wipe(training, kept_gradients(state))
                trace.add({**state, **fed})
                wipe(training, plan.wipe)
                if plan.save is not None:
                    training.save(f"{plan.save}/step-{i + 1}")
                if plan.evaluate and i + 1 >= late:                         # before that, an average is still like the weights
                    with random_numbers(seed) if plan.apart else _nothing():
                        training.evaluate()
                    trace.touched |= differing(state, snapshot(training, trace.start), 0)
            if plan.evaluate:
                trace.scores = ask(training.evaluate, training, trace)
        except Skip:
            raise
        except Exception as e:
            trace.failed(e)
        if own and self.batches is None:
            self.batches = batches
        return trace

    # ------------------------------------------------------------------------------- what this kind of training can do
    def example(self):
        return self.fresh(Plan())

    def repeated(self):
        """The first batch of every group, as often as the group has batches."""
        k = self.accumulate
        return [self.batches[j * k] for j in range(len(self.batches) // k) for _ in range(k)]

    def can_restart(self):
        t = self.fresh(Plan())
        if not (callable(getattr(t, "save", None)) and callable(getattr(t, "load", None))):
            raise Skip("add save(path) and load(path) to your training to test restarts")

    def can_evaluate(self):
        if not callable(getattr(self.fresh(Plan()), "evaluate", None)):
            self.cannot += ("evaluating",)
            raise Skip()

    def best_model(self):
        raise Skip()

    def accumulated_and_whole(self, batches=None, **plan):
        """The usual run and one that gets each group of small batches as one big batch, with the steps to compare."""
        k, name = self.accumulate, accumulate_name(self.make)
        if name is None:
            raise Skip("let make() take an `accumulate` argument to compare with one big batch")
        batches = batches if batches is not None else self.batches
        n = len(batches) // k
        try:
            whole = [self.merge(batches[j * k:(j + 1) * k]) for j in range(n)]
        except Exception as e:
            raise Skip(f"couldn't join {k} batches into one ({type(e).__name__}: {e}); pass merge=your_function") from e
        a = self.run(Plan(batches=batches[:n * k], gradients=True, **plan))
        b = self.run(Plan(batches=whole, joined=k, change={name: 1}, gradients=True, **plan))
        return a, b, [((j + 1) * k, j + 1) for j in range(n)]


class KerasSteps:
    """A compiled Keras model, trained with train_on_batch and stored with model.save."""

    def __init__(self, model):
        self.model = model

    def step(self, batch):
        self.model.train_on_batch(*batch) if isinstance(batch, (tuple, list)) else self.model.train_on_batch(batch)

    def save(self, path):
        self.model.save(path + ".keras")

    def load(self, path):
        self.model = sys.modules["keras"].saving.load_model(path + ".keras", custom_objects=users_objects(self.model))


def prepare(training, plan, trace):
    trace.eps = max(trace.eps, rounding(training))
    if plan.nudge:
        nudge(training, plan.nudge)
    if plan.noise:
        other_random_numbers(training)
    if not plan.dropout:
        layers = [x for top in keras_models(training) for x in top._flatten_layers()]
        for m in [*(x for top in modules(training) for x in top.modules()), *layers]:
            drops = re.search("Drop|StochasticDepth", type(m).__name__)
            for k, v in list(vars(m).items()):
                if isinstance(v, float) and ("drop" in k.lower() or drops and (k in ("p", "rate") or "keep" in k.lower())):
                    setattr(m, k, 1.0 if "keep" in k.lower() else 0.0)
    for m in owners(training, plan.hold):
        m.training, m.train = False, lambda mode=True, m=m: m        # and nobody switches it back
    for i, p in enumerate(torch_weights(training)) if plan.gradients else []:
        p.register_post_accumulate_grad_hook(lambda p, i=i: trace.collected.__setitem__(i, as_array(p.grad)))


@contextmanager
def no_dropout(plan):
    """For `Plan.dropout`, where the share to drop is written into the call, as in F.dropout(x, 0.1)."""
    functional = None if plan.dropout else sys.modules.get("torch.nn.functional")
    names = "dropout", "alpha_dropout", "feature_alpha_dropout", "dropout1d", "dropout2d", "dropout3d"
    before = {k: getattr(functional, k) for k in (*names, "scaled_dot_product_attention")} if functional else {}

    def attention(query, key, value, attn_mask=None, dropout_p=0.0, *args, **kwargs):
        return before["scaled_dot_product_attention"](query, key, value, attn_mask, 0.0, *args, **kwargs)
    for k in before:
        setattr(functional, k, attention if k not in names else lambda input, *args, k=k, **kwargs: before[k](input, 0.0))
    try:
        yield
    finally:
        for k, f in before.items():
            setattr(functional, k, f)


def owners(training, buffers):
    """The PyTorch modules that hold these buffers."""
    return [m for top in modules(training) for path, m in top.named_modules() for b, _ in m.named_buffers(recurse=False)
            if any(q.endswith(f".{path}.{b}" if path else f".{b}") for q in buffers)]


@contextmanager
def watch_precision(trace):
    """Notes the coarsest number format PyTorch layers compute in, for example under autocast. The first step is enough, and
    a hook in every step would keep torch.compile from ever finishing."""
    torch = sys.modules.get("torch") if not trace.after else None

    def look(module, args, out):
        for x in out if isinstance(out, (tuple, list)) else [out]:
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                trace.eps = max(trace.eps, torch.finfo(x.dtype).eps)
    hook = torch.nn.modules.module.register_module_forward_hook(look) if torch is not None else None
    try:
        yield
    finally:
        if hook is not None:
            hook.remove()


@contextmanager
def used_up(training, plan):
    """For `Plan.clear`: a step that changes a weight has used its gradient, so that nothing of it may reach the next one."""
    before = [(p, p.detach().clone()) for p in torch_weights(training)] if plan.clear else []
    trained = in_training(training) if plan.clear else None
    yield
    changed = [not p.equal(old) and (trained is None or id(p) in trained) for p, old in before]    # and not just an average
    for (p, _), used in zip(before, changed):
        if p.grad is not None and p.grad.to_dense().any() and (used or plan.clear == "all" and any(changed)):
            p.grad = None if plan.clear == "gone" else sys.modules["torch"].zeros_like(p.grad)


def updated(before, after):
    """The weights that a step has changed."""
    return {q for q, v in after.items() if v.kind == "weights" and q in before and not np.array_equal(v.value, before[q].value)}


def kept_gradients(state):
    """Sums of gradients that a script keeps by itself, as in JAX. Those of the step before are something else."""
    return {q for q, v in state.items() if v.kind == "grads" and not q.endswith(".grad") and not re.search("prev|last|old", q)}


def ask(evaluate, training, trace):
    """What evaluate() says about the same model: twice with the same random numbers, with others, and with these others
    but without dropout. Each answer is a list of numbers."""
    answers, states = [], []
    for seed, dropout in (1, True), (1, True), (2, True), (2, False):
        plan = Plan(dropout=dropout)
        prepare(training, plan, trace)
        with random_numbers(seed), no_dropout(plan):
            answers.append(_numbers(evaluate()))
        states.append(snapshot(training) if len(states) < 2 else {})
    first, second = states[:2]
    trace.anew = {q for q, v in first.items() if v.kind in ("average", "buffers") and q in second
                  and np.array_equal(v.value, second[q].value)}
    return answers


def _numbers(x, name=""):
    if isinstance(x, Mapping):
        return [v for k in x for v in _numbers(x[k], str(k))]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in _numbers(y, name)]
    timing = re.search(r"(^|_)((run)?time|seconds?)(_|$)", name)           # how long it took says nothing about the model
    a = None if timing else as_array(x)
    return [] if a is None else a.ravel().tolist()


def accumulate_name(make):
    names = _parameters(make)
    return next((n for n in ACCUMULATE_NAMES if n in names), None)


def _parameters(make):
    try:
        return set(inspect.signature(make).parameters)
    except (TypeError, ValueError):
        return set()


def _takes_index(step):
    """Whether step() wants the number of the batch as well."""
    kinds = inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
    try:
        more = [p for p in inspect.signature(step).parameters.values() if p.kind in kinds][1:]
    except (TypeError, ValueError):
        return False
    return bool(more) and (more[0].default is inspect.Parameter.empty or more[0].name in ("i", "index", "step"))


def copied(batch):
    """Some steps change the batch they get, for example by taking the labels out of it, and the next run needs it again."""
    try:
        return copy.deepcopy(batch)
    except Exception:
        return batch


def random_state():
    torch = sys.modules.get("torch")
    return random.getstate(), np.random.get_state(), torch.get_rng_state() if torch is not None else None


def set_random_state(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    if state[2] is not None:
        sys.modules["torch"].set_rng_state(state[2])


@contextmanager
def random_numbers(seed):
    """Fixed random numbers for one step. Afterwards everything goes on as if nobody had drawn any."""
    before = random_state()
    seed_everything(seed)
    try:
        yield
    finally:
        set_random_state(before)


@contextmanager
def guest():
    """Everything twinrun switches for the whole process, and back again afterwards: PyTorch fills memory that nobody has written
    to with NaN, so that using it by mistake shows, and prefers operations that give the same result every time. Lightning and
    Transformers don't say the same things before every run. And random numbers, Accelerate and Keras go on as if nothing had
    happened."""
    torch, accelerate, bars = (sys.modules.get(x) for x in ("torch", "accelerate.state", "transformers.utils.logging"))
    loggers = [logging.getLogger(x) for x in ("lightning.pytorch", "lightning.fabric", "pytorch_lightning", "lightning_fabric")]
    levels = [x.level for x in loggers]
    for x in loggers:
        x.setLevel(max(x.level, logging.WARNING))
    shared = [getattr(accelerate, x)._shared_state for x in ("PartialState", "AcceleratorState", "GradientState") if accelerate]
    before = [dict(x) for x in shared]
    keras = sys.modules.get("keras.src.backend.common.global_state")                         # its seed, and how it counts layers
    known = dict(vars(keras.GLOBAL_STATE_TRACKER)) if keras else {}
    if torch is not None:
        strict = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        gradients = torch.is_grad_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
    bars, said = bars if bars and bars.is_progress_bar_enabled() else None, set()

    def new(record):
        text = record.getMessage()
        return not (text in said or said.add(text))
    handlers = list(logging.getLogger("transformers").handlers)
    for x in handlers:
        x.addFilter(new)
    try:
        with random_numbers(0):
            yield
    finally:
        for x, level in zip(loggers, levels):
            x.setLevel(level)
        for x in handlers:
            x.removeFilter(new)
        for x, old in zip([*shared, *([vars(keras.GLOBAL_STATE_TRACKER)] if keras else [])], [*before, known]):
            x.clear()
            x.update(old)
        if torch is not None:
            torch.use_deterministic_algorithms(strict[0], warn_only=strict[1])
            torch.set_grad_enabled(gradients)
        if bars:
            bars.enable_progress_bar()


def checkpoints(folder):
    """After which steps something was saved into this folder."""
    return {int(m[1]) for name in os.listdir(folder) if (m := re.match(r"(?:step|checkpoint)-(\d+)", name))}


def new_process(seed):
    """Every run stands for a new start of the script, so nothing is left of what Accelerate remembers between two runs, and
    Keras counts its layers from the beginning."""
    seed_everything(seed)
    if naming := sys.modules.get("keras.src.utils.naming"):
        naming.reset_uids()
    if "torch" in sys.modules:
        sys.modules["torch"].set_grad_enabled(True)
    accelerate = sys.modules.get("accelerate.state")
    if accelerate is not None:
        accelerate.AcceleratorState._reset_state(True)
        accelerate.GradientState._reset_state()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)
    keras = sys.modules.get("keras")
    if keras is not None and hasattr(keras, "utils"):
        keras.utils.set_random_seed(seed)


# -------------------------------------------------------------------------------------------------- broken batches
@contextmanager
def _nothing():
    yield


def broken(training, batch, plan):
    """The batch as it reaches a training when something went wrong: NaN inputs if it has decimal inputs, and in
    PyTorch NaN gradients in any case. plan.bad_value=0 stands for a batch that adds nothing."""
    params, value = torch_weights(training), plan.bad_value
    if math.isnan(value):
        broken, hit = _with_nan(batch) if plan.bad_inputs else (batch, False)
        batch = broken if hit else batch
        if not hit and not params:
            raise Skip("I don't know how to break a batch of this training")
    elif not params:
        raise Skip()

    @contextmanager
    def hooks():
        handles = [p.register_hook(lambda g: g * value) for p in params]
        try:
            yield
        finally:
            for h in handles:
                h.remove()
    return batch, hooks()


def _with_nan(x):
    torch, jax = sys.modules.get("torch"), sys.modules.get("jax")
    if isinstance(x, (dict, UserDict)):
        parts = {k: _with_nan(v) for k, v in x.items()}
        return _filled(x, {k: v for k, (v, _) in parts.items()}), any(h for _, h in parts.values())
    if isinstance(x, (list, tuple)):
        parts = [_with_nan(v) for v in x]
        return _filled(x, [v for v, _ in parts]), any(h for _, h in parts)
    if torch is not None and isinstance(x, torch.Tensor):
        return (x * math.nan, True) if x.is_floating_point() else (x, False)
    if isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.floating):
        return x * np.asarray(math.nan, x.dtype), True
    if jax is not None and isinstance(x, jax.Array) and jax.numpy.issubdtype(x.dtype, jax.numpy.floating):
        return x * math.nan, True
    return (math.nan, True) if isinstance(x, float) else (x, False)


def _filled(x, values):
    """A dict, list or tuple like x, with these values instead. Batches made by Hugging Face have a dict type of their own."""
    if isinstance(x, (dict, UserDict)):
        new = copy.copy(x)
        new.update(values)
        return new
    return type(x)(*values) if hasattr(x, "_fields") else type(x)(values)


def merge_batches(parts):
    """Several batches joined along the first axis: tensors, arrays, and tuples, lists or dicts of them."""
    if any(len({len(x) for x in columns(batch)}) > 1 for batch in parts):
        raise TypeError("the parts of a batch have different lengths, so I can't tell which entries belong to the same example")
    return _joined(parts)


def _joined(parts):
    x = parts[0]
    torch, jax = sys.modules.get("torch"), sys.modules.get("jax")
    if isinstance(x, (dict, UserDict)):
        return _filled(x, {k: _joined([p[k] for p in parts]) for k in x})
    if isinstance(x, (list, tuple)):
        if any(map(one_per_entry, parts)):
            return _filled(x, [y for p in parts for y in p])
        return _filled(x, [_joined([p[i] for p in parts]) for i in range(len(x))])
    if torch is not None and isinstance(x, torch.Tensor):
        return torch.cat(parts)
    if jax is not None and isinstance(x, jax.Array):
        return jax.numpy.concatenate(parts)
    if isinstance(x, np.ndarray):
        return np.concatenate(parts)
    raise TypeError(f"don't know how to join {type(x).__name__}")


# ------------------------------------------------------------------------------------------------------- distances
MODEL = ("weights", "average", "buffers")


def distance(a, b, kinds=MODEL, aside=None):
    """How far apart two states are, over all entries of these kinds, without the numbers marked in `aside`. Infinite if
    only one of them is broken or doesn't have all of them."""
    total = 0.0
    for k in {k for state in (a, b) for k, v in state.items() if v.kind in kinds}:         # frozen in one, trained in the other?
        if k not in a or k not in b:
            return math.inf
        x, y = _in_common(a[k], b[k])
        if x.shape != y.shape:
            return math.inf
        d = gap(x[~aside[k]], y[~aside[k]]) if aside and k in aside else gap(x, y)
        if math.isinf(d):
            return math.inf
        total += d * d
    return math.sqrt(total)


def _in_common(x, y):
    """The values of two entries. Buffers that grow with the longest batch so far, such as tables of positions, may be longer in
    one run than in the other, so only the part that both have counts."""
    if x.kind == y.kind == "buffers" and x.value.ndim == y.value.ndim:
        both = tuple(slice(min(n)) for n in zip(x.value.shape, y.value.shape))
        return x.value[both], y.value[both]
    return x.value, y.value


def gap(x, y):
    """Euclidean distance between two arrays; equal NaNs and infinities count as equal, one-sided ones as infinite."""
    if x is y:
        return 0.0
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    fx, fy = np.isfinite(x), np.isfinite(y)
    if not np.array_equal(fx, fy):
        return math.inf
    odd = ~fx
    if odd.any() and not np.array_equal(x[odd], y[odd], equal_nan=True):
        return math.inf
    d = x[fx] - y[fx]
    return float(np.sqrt(np.dot(d.ravel(), d.ravel())))


def only_rounding(a, b):
    """The numbers in the weights that only move because of rounding, seen from two runs that differ by a rounding step.
    Their gradient is zero otherwise, as for the key bias in attention or a bias in front of batch norm, and optimizers
    like Adam turn that into steps of ordinary size. Returns {name: mask}."""
    way, off, steps = {}, {}, range(a.first + 1, min(a.last, b.last) + 1)
    for q, start in a.start.items():
        if start.kind == "weights":
            way[q] = np.max([np.abs(np.asarray(a.at(s)[q].value - start.value)) for s in steps], axis=0)
            off[q] = np.max([np.abs(np.asarray(a.at(s)[q].value - b.at(s)[q].value)) for s in steps], axis=0)
    typical = np.median(np.concatenate([w.ravel() for w in way.values()]))
    out = {}
    for q in way:
        mask = (off[q] > 0.1 * way[q]) & (off[q] > 0.01 * typical)
        if mask.any():                                       # some move the same way by chance, so where there are many ...
            out[q] = mask if mask.mean() < 0.1 else np.ones_like(mask)
    most = sum(m.sum() for m in out.values()) > sum(w.size for w in way.values()) / 2
    return {} if most else out                               # ... it is all of them, and if it is most, it is the training


def spoiled(before, after):
    """The entries that have become NaN or infinite. Some are so by design, such as a mask of -inf."""
    return {q: (v.kind,) for q, v in after.items() if not np.isfinite(v.value).all()
            and (q not in before or np.isfinite(before[q].value).all())}


def finite(state, kinds=("weights",)):
    return all(np.isfinite(v.value).all() for v in state.values() if v.kind in kinds)


def differing(a, b, rtol):
    """Entries that aren't the same in two states, as {name: (kind, a, b)}; None where one side doesn't have it."""
    out = {}
    for k in list(a) + [k for k in b if k not in a]:
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            present = x or y
            if np.any(present.value != 0):              # all zeros and "not there" mean the same to an optimizer
                out[k] = (present.kind, x and x.value, y and y.value)
            continue
        if x.value is y.value:
            continue
        both = _in_common(x, y)
        if both[0].shape == both[1].shape:
            d = gap(*both)
            size = max(float(np.sqrt(np.nansum(np.square(v[np.isfinite(v)], dtype=np.float64)))) for v in map(np.asarray, both))
            if not math.isinf(d) and d <= rtol * size + 1e-12:
                continue
        out[k] = (x.kind, x.value, y.value)
    return out
