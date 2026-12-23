"""The checks. Each one runs the same training in a second way that has to end in the same place, and says in plain
words what is wrong if it doesn't."""
from __future__ import annotations

import math
import re
import tempfile
import time
from contextlib import suppress
from dataclasses import replace
from itertools import groupby, islice

import numpy as np

from .data import compare_data, other_batch, taken_away
from .report import Report, Result, listed, lost, memory, percent, ratio, times, when
from .runs import (
    MODEL,
    Loop,
    Plan,
    Skip,
    checkpoints,
    differing,
    distance,
    finite,
    guest,
    kept_gradients,
    merge_batches,
    modules,
    only_rounding,
    owners,
    spoiled,
    torch_weights,
    updated,
)
from .state import is_key

WEIGHTS, AVERAGES = ("weights",), ("weights", "average")
FIRST = "same twice", "weights move", "old gradients", "loss goes down", "precision", "data order"
THEN = "restart", "evaluating", "batch order", "accumulation", "broken batch", "running longer", "best model", "same", "different"


def check(make, batches=None, accumulate=1, same=(), different=(), merge=None, skip=(), steps=12) -> Report:
    """Run a training several times in ways that must give the same result, and report where they don't.

    make         builds everything from scratch, like the top of your script, and returns an object with step(batch).
                 With save(path) and load(path) restarts are tested too, with evaluate() whether evaluating is harmless.
                 It may also return a transformers.Trainer, a Lightning (trainer, module, data) or a compiled Keras model.
    batches      a few small batches (about 12). Leave them out if make() returns a trainer that has its own data, or if
                 your object has a next_batch() that gets the data like your script does. Then restarts are also tested
                 for data that starts over.
    accumulate   how many batches your training collects before it updates the weights.
    same         settings that must not change the result, for example [{"compile": True}]; passed to make().
    different    settings that must change the result, for example [{"weight_decay": 0.1}]; passed to make().
    merge        how to join several batches into one, if they aren't tensors, arrays, or tuples and dicts of them.
    skip         names of checks to leave out, as they stand in the report.
    steps        how many steps to make with next_batch().
    """
    for name, settings in ("same", same), ("different", different):
        if isinstance(settings, dict) or not all(isinstance(x, dict) for x in settings):
            raise TypeError(f'{name}= takes a list of settings for make(), for example {name}=[{{"lr": 0.1}}]')
    skip = [skip] if isinstance(skip, str) else list(skip)
    if wrong := [x for x in skip if x not in FIRST + THEN]:
        raise ValueError(f"skip= takes the names of checks, and {wrong[0]!r} isn't one of them: {', '.join(FIRST + THEN)}")
    with guest():
        return _check(_subject(make, batches, accumulate, merge, steps), same, different, skip)


def _check(subject, same, different, skip):
    t0 = time.time()
    inner, runs, report = subject.run, [0], Report()

    def counted(plan=Plan()):
        runs[0] += 1
        return inner(plan)
    subject.run = counted

    def add(name, fn, *args):
        if name in skip:
            return
        try:
            result = fn(*args)
        except Skip as e:
            result = ("skip", str(e)) if str(e) else None
        except Exception as e:                         # the other checks may still find something
            result = "error", f"This check broke down, which is twinrun's fault: {type(e).__name__}: {e}"
        if result:
            report.results.append(Result(name, *result))

    base = subject.run()
    if base.error or not base.after:
        raise RuntimeError(f"the training stops by itself, before any test: {base.error or 'it made no step'}" + subject.indexed *
                           ". step() gets one whole batch and, as its second argument, the number of the step") from base.cause
    subject.steps = base.last
    weights = {q: v.value.shape for q, v in base.start.items() if v.kind == "weights"}
    if gone := [q for q, shape in weights.items() if any(q not in state or state[q].value.shape != shape for state in base.after)]:
        raise RuntimeError(f"the training adds or replaces weights on the way ({listed(gone)}), for example by pruning them or "
                           "by making a layer bigger. twinrun can only compare weights that are there from the first batch on and "
                           "keep their name and their shape")
    if weights:
        ruler = Ruler(subject, base)
        add("same twice", _twice, base, ruler)
    else:
        report.results.append(Result("weights move", "FAIL", "I can't find any weights. Keep the model (or the parameters) as an "
                                                             "attribute of your training object."))
    if not report.failed:                                   # nothing can be compared if two equal runs already differ
        add("weights move", _moves, base, subject.window, ruler)
        add("old gradients", _old_gradients, subject, base, ruler)
        add("loss goes down", _learns, subject, ruler)
        add("precision", _precision, base, subject.window)
        add("data order", _repeats, subject, base)
    not_asked = {"best model", *("batch order", "accumulation") * (subject.accumulate < 2), *["same"] * (not same),
                 *["different"] * (not different)}
    if any(r.check != "data order" for r in report.failed):
        with suppress(Skip):                           # then it is one of those the subject can't have
            subject.can_evaluate()
        report.later = [name for name in THEN if name not in {*not_asked, *subject.cannot, *skip}]
    else:
        with tempfile.TemporaryDirectory(prefix="twinrun-") as tmp:
            add("restart", _restart, subject, base, ruler, tmp)
        add("evaluating", _evaluating, subject, base, ruler)
        add("batch order", _order, subject, base, ruler)
        add("accumulation", _accumulation, subject, base, ruler, any(r.check == "batch order" for r in report.failed))
        add("broken batch", _broken, subject, base, ruler)
        add("running longer", _longer, subject, base)
        add("best model", _best, subject)
        for change in same:
            add("same", _setting, subject, base, ruler, dict(change), True)
        for change in different:
            add("different", _setting, subject, base, ruler, dict(change), False)
    report.left_out = [name for name in subject.cannot if name not in not_asked]
    report.runs, report.seconds = runs[0], time.time() - t0
    return report


def _subject(make, batches, accumulate, merge, steps):
    if batches is None:
        made = make()
        if not callable(getattr(made, "next_batch", None)):
            from .trainers import find
            return find(make, made)
    else:
        batches = list(batches if hasattr(batches, "__len__") else islice(batches, steps))        # a stream may never end
        if not batches:
            raise ValueError("twinrun needs a few batches to train on, for example 12 small ones")
    return Loop(make, batches, accumulate, merge, steps)


def _without_the_nudge(nudged, base):
    """If a model computes in 16 bits, but keeps its weights in 32, only what training makes of the nudge is rounding, and not the
    nudge itself."""
    extra = {q: v.value - base.start[q].value for q, v in nudged.start.items() if base.eps > 1e-6 and q in base.start
             and v.kind == "weights" and v.dtype not in ("float16", "bfloat16")}
    return replace(nudged, after=[{q: replace(v, value=v.value - extra[q]) if q in extra else v for q, v in state.items()}
                                  for state in nudged.after]) if extra else nudged


class Ruler:
    """Measures differences as a share of how far training moved the weights.

    `exact` is the limit for runs that do the very same arithmetic, such as a restart. `limit` is for runs that add
    things up in another order: there rounding alone makes a difference, and how much is measured by starting one run
    from weights that are off by a single rounding step."""

    exact = 1e-5

    def __init__(self, subject, base):
        self.aside, self.moved = {}, distance(base.start, base.after[-1], WEIGHTS) or 1.0
        self.base, self.rough = base, base.eps > 1e-6                                         # rough: it computes in 16 bits
        self.noise, self.limit, self.random = 0.0, self.exact, False
        self.fixed = {"batches": subject.batches} if subject.replays else {}
        self.quiet = None                                                                     # can dropout be switched off?
        self.alone = ""                                             # why a batch can't be moved or joined to others, see `_order`
        self.kept = ()                                              # weights whose gradients last, see `_old_gradients`
        self.twin = twin = subject.run()
        self.again = self.compare(twin, base) if twin.last == base.last else math.inf
        if math.isinf(self.again):
            return
        nudged = subject.run(Plan(nudge=base.eps))
        if not self.rough and not nudged.error:
            self.aside = only_rounding(base, nudged)
            self.moved = distance(base.start, base.after[-1], WEIGHTS, self.aside) or 1.0
        noise = self.compare(_without_the_nudge(nudged, base), base)
        self.noise = noise if math.isfinite(noise) else 0.0
        self.limit = max(self.exact, (1 if self.rough else 10) * self.noise)     # healthy trainings stay below a fifth of `noise`
        if all(np.array_equal(v.value, nudged.start[q].value) for q, v in base.start.items() if v.kind == "weights"):
            self.limit = 1e-3                                                    # weights that can't be reached from outside
        self.random = self.compare(subject.run(Plan(noise=True, **self.fixed)), base) > self.limit         # dropout and the like

    def without_dropout(self, subject):
        """Plan settings under which runs can be compared that don't draw the same random numbers."""
        if self.quiet is None:
            calm = subject.run(Plan(dropout=False, **self.fixed))
            self.random |= self.compare(calm, self.base) > self.limit           # a script that sets a seed in every step hides it
            self.quiet = self.random and \
                self.compare(calm, subject.run(Plan(dropout=False, noise=True, **self.fixed))) <= self.limit
        if self.random and not self.quiet:
            raise Skip("this training draws random numbers that I can't switch off, such as noise, or dropout in JAX. To have this "
                       "tested, leave dropout out, and draw noise in next_batch(), as a part of the batch")
        return {"dropout": False} if self.random else {}

    def off(self, a, b, kinds=MODEL):
        return distance(a, b, kinds, self.aside) / self.moved

    def compare(self, a, b, pairs=None, kinds=MODEL):
        """The largest difference between two runs after any step they share."""
        if a.error or b.error:
            return math.inf
        steps = pairs or [(s, s) for s in range(max(a.first, b.first) + 1, min(a.last, b.last) + 1)]
        return max((self.off(a.at(i), b.at(j), kinds) for i, j in steps), default=0.0)

    def alike(self, off, limit=None):
        """Whether two results are the same up to rounding."""
        limit = limit or self.limit
        if 0.05 < off <= limit:
            raise Skip(f"rounding alone could explain a difference of {percent(limit)} here, so I can't tell. Try a higher "
                       "learning rate, more steps or SGD")
        return off <= limit

    def within(self, limit=None):
        """What to add to an "ok" if a difference worth knowing could hide behind rounding."""
        limit = limit or self.limit
        return f" (Rounding would hide differences below {percent(limit)}.)" if limit > 1e-3 else ""

    def bad(self, off):
        """Differences below 5% can still come from rounding, in optimizers that jump at a threshold."""
        return "FAIL" if off > 0.05 else "note"

    def words(self, off, a=None, b=None, named=()):
        """How far apart two runs are. With the runs themselves it also sees if only buffers differ and no weight does. `named`
        are entries that the report already lists."""
        if math.isinf(off):
            return "In one of the two runs weights are NaN or missing, in the other they are fine."
        if a and self.compare(a, b, kinds=WEIGHTS) <= max(self.exact, min(self.limit, 0.01 * off)):
            end = min(a.last, b.last)
            other = {q: v for q, v in differing(a.at(end), b.at(end), 1e-6).items() if v[0] in ("buffers", "average")}
            if other and set(other) <= set(named):
                return "The weights themselves come out the same."
            return f"The weights stay the same, but not the {lost(other) or 'model buffers in between'}."
        off = self.compare(a, b, kinds=WEIGHTS) if a else off     # and not averages or buffers, which may be of another size
        text = f"The weights are off by up to {percent(off)} of what training changed"
        if off < self.noise:                                      # two runs with the same rounding, that differ all the same
            return text + ". In this training a single rounding step can do as much, so that says little about how serious it is."
        return f"{text} (rounding alone: {percent(self.noise)})."


# ------------------------------------------------------------------------------------------------------ the checks
def _twice(base, ruler):
    twin = ruler.twin
    if ruler.again <= ruler.exact:
        return "ok", "Running it twice gives exactly the same model."
    if twin.error or twin.last != base.last:
        what = f"stops with an error: {twin.error}" if twin.error else f"makes {twin.last} steps instead of {base.last}"
        return "FAIL", f"The same training, started a second time, {what}. make() has to build everything anew, the data too. " \
                       "Perhaps the first run has used up something that was made outside of it, such as an iterator over the data."
    text = "Two runs with the same seed, data and settings give different weights, so nothing else can be compared. "
    if ruler.off(twin.start, base.after[-1], WEIGHTS) <= ruler.exact:
        return "FAIL", text + "The second one starts with the weights the first one ended with. make() has to build everything " \
                              "anew, the model too, and not use what was built outside of it."
    if ruler.off(twin.start, base.start, WEIGHTS) > ruler.exact:
        return "FAIL", text + "They already start from different weights, so something is drawn at random that no seed reaches."
    if other := other_batch(base, twin):
        return "FAIL", text + f"They don't get the same data from step {other[0]} on. Either something that was made " \
                              "outside of make() goes on where the first run stopped, such as a data loader with its own " \
                              "generator, or the data are drawn at random and no seed reaches them."
    off = ruler.compare(twin, base, kinds=WEIGHTS)
    return "FAIL", text + "Perhaps something is kept outside of make(), such as a global counter: it goes on where the first run " \
        "stopped. " + (f"The weights are off by up to {percent(off)} of what training changed." if off > ruler.exact else
                       ruler.words(ruler.again, twin, base))


def _moves(base, k, ruler):
    end = base.after[-1]
    weights = [q for q, v in base.start.items() if v.kind == "average" and any(q + ".grad" in state for state in base.after)
               or any(q in state and state[q].kind == "weights" for state in (base.start, *base.after))]
    if not finite(end):
        s = next(s for s in range(1, base.last + 1) if not finite(base.at(s)))
        others = {q: v for q, v in spoiled(base.start, base.at(s)).items() if v[0] not in ("weights", "grads", "counter")}
        return "FAIL", f"The weights turn into NaN or infinity at step {s} of a normal run" + \
            (f", together with the {lost(others)}." if others else ".")
    still = {q for q in weights if all(np.array_equal(base.start[q].value, state[q].value) for state in base.after)}
    if len(still) == len(weights):
        return "FAIL", f"Training runs, but not a single weight changes in {base.last} steps." + \
            (" If the optimizer waits at first, as RAdam does, give it more batches." if base.last < 8 * k else "")
    if all(q in end and np.array_equal(base.start[q].value, end[q].value) for q in weights if q in base.start):
        return "FAIL", "Training ends with exactly the weights it started from, although they changed on the way."
    notes = []
    if still:
        notes.append(f"{len(still)} of {len(weights)} weight tensors never change: {listed([q for q in weights if q in still])}. "
                     "Either the optimizer never got them, or their gradient is always zero, or so is the update made from it.")
    at, between = _updates(base, k)
    if len(at) > 1 and (every := math.gcd(*at)) > k:
        notes.append(f"The weights only change every {every} batches. Call check() with accumulate={every}, so that this is tested "
                     "too.")
    elif between:
        notes.append(f"The weights change after batch {listed(at, 6)}. With accumulate={k} that should be every {k} batches. Is "
                     "this number right, does an epoch end in between, or are they changed at the wrong moment?")
    aside = ""
    if ruler.aside:
        aside = f" Some numbers in {listed(sorted(ruler.aside))} only move through rounding, because their gradient is zero " \
                "otherwise. That is harmless, and I leave them out of all comparisons."
    if notes:
        return "note", " ".join(notes) + aside
    resting = [q for q, v in base.start.items() if v.kind == "average"
               and all(q in state and np.array_equal(state[q].value, v.value) for state in base.after)]
    rest = f", except for {len(resting)} that stay as they are ({listed(resting)})" if resting else ""
    return "ok", f"All weights are being trained{rest}.{aside}"


def _updates(base, k):
    """The steps at which the weights change, and those among them where no update is due yet."""
    at = [s for s in range(1, base.last + 1) if updated(base.at(s - 1), base.at(s))]
    return at, [s for s in at if s % k and s < base.last]


def _same_rhythm(base, k):
    """Batches can only be put together k at a time if the training also updates its weights every k batches."""
    at, between = _updates(base, k)
    if len(at) > 1 and math.gcd(*at) > k or between and not set(range(k, base.last + 1, k)) <= set(at):
        raise Skip("the weights don't change when `accumulate` says so")
    return between


def _old_gradients(subject, base, ruler):
    """PyTorch adds new gradients to the old ones until someone clears them. Here twinrun does that itself once they are used, also
    with sums of gradients that a script keeps by itself."""
    k, (at, between) = subject.window, _updates(base, subject.window)
    example, kept = subject.example(), sorted({q for state in base.after for q in kept_gradients(state)})
    if not at or not (kept or modules(example) or torch_weights(example)):
        raise Skip()
    first, *others = gaps = [b - a for a, b in zip([0, *at], at)]
    irregular = max(gaps) > k or gaps.count(k) < len(gaps) / 2 if between else first % min(others, default=1)
    if irregular:                                      # which it isn't if only the end of an epoch comes a little early
        raise Skip(f"the weights change after batch {listed(at, 6)}, and gradients that are left then may be meant for the next "
                   "update")
    t = subject.run(Plan(clear="used"))
    if (off := ruler.compare(t, base)) > ruler.exact:
        without = subject.run(Plan(clear="gone"))
        if t.error or without.error or len(_updates(without, k)[0]) < 0.7 * len(at):
            raise Skip("this training makes each update before it computes the next gradients, so I can't tell what is left over")
        why = f"Is {listed(kept, 2)} set back to zero after each update?" if kept else \
            "Is zero_grad() missing, or in the wrong place?"
        return "FAIL", f"Gradients that are left after an update get added to the next ones. {why} " + \
            "With several networks, the loss of one can also leave gradients in another. " * (len(modules(example)) > 1) + \
            ruler.words(off, t, base)
    t = subject.run(Plan(clear="all"))                 # and those of weights that an update leaves as they are
    if t.error or (off := ruler.compare(t, base)) <= ruler.exact:
        return "ok", "No gradients are left over from earlier steps."
    changed = {s: updated(base.at(s - 1), base.at(s)) for s in at}
    ruler.kept = {q for s in at for q, v in base.at(s).items() if v.kind == "weights" and q not in changed[s]
                  and q + ".grad" in base.at(s) and base.at(s)[q + ".grad"].value.any()}
    late, names = [s for s in at if ruler.kept & changed[s]], listed(sorted(ruler.kept) or ["some weights"])
    if not late:
        return ruler.bad(off), f"The gradients of {names} are never used and never cleared, so they pile up. Something still " \
                               "counts them, for example clipping over all gradients together. " + ruler.words(off, t, base)
    if late == at[-len(late):]:
        return ruler.bad(off), f"{names} only train from step {late[0]} on, but the gradients of all steps before that " \
                               "are still there and go into the first update. Is zero_grad() missing for weights that are " \
                               "frozen for a while? " + ruler.words(off, t, base)
    return "note", f"The gradients of {names} stay after updates that don't change these weights, and get added to the next " \
                   "ones. That is right if they are meant to be updated less often, with all batches in between."


def _learns(subject, ruler):
    """The oldest test there is: training on one batch again and again must bring its loss down."""
    n = subject.steps
    t = subject.run(Plan(order=(0,) * n, dropout=not ruler.random))
    if t.error or len(t.losses) < n or not all(isinstance(x, float) for x in t.losses):
        subject.cannot = ("loss goes down", *subject.cannot)
        raise Skip()
    first, last = t.losses[0], t.losses[-1]
    if last < first:
        return "ok", "Trained on a single batch, the loss goes down."
    return "note", f"Trained {n} times on the same batch, the loss doesn't go down: {first:.4g} at first, {last:.4g} at the " \
                   "end. If it is a loss that should, look for a wrong sign or a learning rate that doesn't fit. With a GAN, " \
                   "in reinforcement learning or with a queue of older examples that can be all right."


def _precision(base, k):
    """Weights and optimizer memory kept in 16 bits, where small changes are rounded away."""
    start, end, text = base.at(k) if base.last > k else base.start, base.after[-1], ""       # an average begins as a copy
    low = {q: v for q, v in start.items() if v.dtype in ("float16", "bfloat16") and q in end}
    stuck = {q: v.value == end[q].value for q, v in low.items() if v.kind in AVERAGES}
    stuck = {q: x for q, x in stuck.items() if low[q].kind == "weights" or not x.all()}      # frozen weights stand still on purpose
    if stuck := {q: x for q, x in stuck.items() if x.mean() > 0.5}:
        share = sum(x.sum() for x in stuck.values()) / sum(x.size for x in stuck.values())
        text = f"{listed(stuck, 2)} {'is' if len(stuck) == 1 else 'are'} stored in {low[next(iter(stuck))].dtype}, and " \
               f"{percent(share)} of these numbers didn't change once in {base.last} steps: the updates are smaller than one " \
               "rounding step of this format and get lost. "
    if squares := [q for q, v in end.items() if v.kind == "optimizer" and v.dtype == "bfloat16"
                   and re.search(r"exp_avg_sq|\bnu\b|velocity", q)]:
        text += f"The optimizer keeps its average of squared gradients in bfloat16 ({listed(squares, 2)}). With the usual beta2 " \
                "of 0.999 it can grow there but never shrink again, so after a phase of large gradients all steps stay too small. "
    if not text:
        raise Skip()
    return "note", text + "Weights in float32 with autocast avoid this."


def _repeats(subject, base):
    """Data that the training gets for itself: does every batch come several times in a row, or do they all come again in the
    same order, as if every epoch was the first?"""
    data = [x for state in base.after if "data" in state for x in state["data"].value.tolist()]
    m = len(set(data))
    if not subject.own_data or not data:
        raise Skip()
    first, *others, last = [len(list(same)) for _, same in groupby(data)] + [0] * (m == 1)
    if m > 1 and first > 1 and last <= first and set(others) <= {first}:
        if subject.workers not in (None, first):
            return "ok", f"Every batch comes {first} times in a row. Here that can't be the fault of data loader workers, so it " \
                         "must be on purpose."
        return "FAIL", f"Every batch comes {first} times in a row. If a data loader with several workers makes them, all workers " \
                       "make the same ones: give each worker its own part of the data, or its own random numbers. If it is meant " \
                       'to be like this, as in PPO, leave this check out: skip=["data order"].'
    if m == len(data) or any(d != data[i % m] for i, d in enumerate(data)):
        for e in range(4, len(data) - 3):                     # e batches earlier, was the order the same for the last few?
            if (n := next((i for i in range(len(data) - e) if data[-1 - i] != data[-1 - i - e]), len(data) - e)) >= min(e, 5):
                return "note", f"The last {n} batches already came {e} steps earlier, in the same order. If these are two " \
                               "epochs, nothing shuffles the data between them."
        return "ok", "The data doesn't repeat in the same order."
    return "note", f"{len(data)} steps saw only {m} different batch{'es' * (m > 1)}, in the same order again and again. If that " \
                   "is more than one epoch, nothing shuffles the data in between."


def _restart(subject, base, ruler, tmp):
    """Every checkpoint of one run is loaded in a new run, which must go on like the first one."""
    subject.can_restart()
    k, n = subject.window, subject.steps
    saved = subject.run(Plan(save=f"{tmp}/a"))
    if saved.error:
        return "FAIL", f"Saving a checkpoint stops with an error: {saved.error}"
    if (off := ruler.compare(saved, base)) > ruler.exact:
        return "FAIL", "Saving a checkpoint changes the training that follows. " + ruler.words(off, saved, base)
    cuts = sorted(checkpoints(f"{tmp}/a") & set(range(1, n)))
    if not cuts:
        raise Skip("save(path) wrote nothing before the last step")
    runs = {c: subject.run(Plan(load=(f"{tmp}/a", c))) for c in cuts}
    status, about, other = _data_after(subject, saved, runs, tmp, k)
    if status == "FAIL":
        return status, about
    data = ruler.fixed if other else {}                                                # everything else needs the same data
    given = "With the same data, resuming" if data else "Resuming"
    runs = {c: t for c, t in runs.items() if c not in other} | \
        {c: subject.run(Plan(load=(f"{tmp}/a", c), **data)) for c in other if data}
    if not runs:
        return "note", about + " With other data I can't compare anything else."

    cuts, text = sorted(runs), ""
    errors = {c: t.error for c, t in runs.items() if t.error}
    length = [c for c in cuts if c not in errors and runs[c].last != n]
    failed = {c: off for c in cuts if c not in errors and (off := ruler.compare(runs[c], saved)) > ruler.exact}
    if length:
        c = length[0]
        gone = lost(_forgotten(saved, runs[c], k))
        return "FAIL", f"A restarted training has the wrong length {when(length, cuts, k)}. Stopped after step {c}, it makes " \
                       f"{runs[c].last - c} more steps instead of {n - c}." + (f" Not restored: {gone}." if gone else "")
    if failed:
        status, text = _changed(saved, runs, failed, ruler, k)
        if status == "note" or any(c % k == 0 for c in failed):
            return status, text
        if subject.inside:
            return "note", f"{text} {subject.inside}"
    elif errors:
        c = min(errors)
        return "FAIL", f"Restarting from the checkpoint of step {c} stops with an error: {errors[c]}"
    stops = [c for c in cuts if c % k == 0 or not failed]
    if what := _second_restart(subject, base, ruler, tmp, stops, data):
        return "FAIL", (f"{text} Between two updates one" if text else "One") + f" restart is fine, but {what}"
    if text:
        return "FAIL", text
    where = "after any step" if len(cuts) == n - 1 else f"after step{'s' * (len(cuts) > 1)} {listed(cuts, 6)}"
    text = f"{given} from a checkpoint gives the same model, {where}" + \
        ", and twice in a row" * (len(stops) > 1) + (f". {about}" if about else ".")
    missed = {q: v for c in cuts for q, v in _without_effect(base, saved, runs[c], k).items()}
    if missed:
        return "note", f"{text} Not restored, although {'with the same data ' if data else ''}it makes no difference in " \
                       f"these {n} steps: {lost(missed, True)}."
    return status, text


def _changed(saved, runs, failed, ruler, k):
    """How restarts change the result, and what the checkpoint didn't bring back."""
    gone = {c: _forgotten(saved, runs[c], k, ruler.kept) for c in failed}
    c, worst = min(failed, key=lambda c: (c % k > 0, not gone[c], c)), max(failed, key=failed.get)      # best right after an update
    said, s = {q.split(" of ")[0] for q in gone[c]}, min(c + 1, runs[c].last)                   # some freeze layers in step()
    what = _switched(saved.at(s), runs[c].at(s))
    more = lost({q: v for other in gone.values() for q, v in other.items() if q.split(" of ")[0] not in said})
    if gone[c]:
        what += f"Not restored: {lost(gone[c])}. "
    elif later := _later(saved, runs[c]):
        what += f"Right after loading, every number I can see is the same{later}"
    what += f"At other steps also: {more}. " if more else ""
    text = f"Resuming from a checkpoint gives a different model {when(sorted(failed), sorted(runs), k)}. " + \
        (what or "Right after loading, every number I can see is the same, so it is something I can't see, such as a setting of "
                 "the optimizer or data kept in memory. ") + \
        ruler.words(failed[worst], runs[worst], saved, {q for diff in gone.values() for q in diff})
    if not what and failed[worst] < ruler.noise:
        return "note", text + " It may be harmless, for example other random numbers."
    return "FAIL", text


def _switched(before, after):
    """Weights that are frozen after loading although they were trained before, or the other way around."""
    for was, now, text in (("weights", "average", "Not trained any more"), ("average", "weights", "Not frozen any more")):
        if names := [q for q, v in before.items() if v.kind == was and q in after and after[q].kind == now]:
            return f"{text}: {listed(names)}. "
    return ""


def _second_restart(subject, base, ruler, tmp, stops, data):
    """Restarts, goes on until the next stop, and restarts again from there. Tried at a few stops. Returns what goes wrong."""
    pairs, k, errors = list(zip(stops, stops[1:])), subject.window, {}
    ends = [i for i, (c, _) in enumerate(pairs) if c in subject.ends][:1]
    for c, d in sorted({pairs[min(i, len(pairs) - 1)] for i in (0, k - 1, len(pairs) // 2, *ends)} if pairs else ()):
        t = subject.run(Plan(load=(f"{tmp}/a", c), save=f"{tmp}/b{c}", stop=d, **data))
        t = t if t.error else subject.run(Plan(load=(f"{tmp}/b{c}", d), **data))
        if t.error:
            errors[d] = t.error
            continue
        if t.last != base.last:
            what = f"It makes {t.last - d} more steps instead of {base.last - d}."
        elif other_batch(base, t):
            what = "It goes on with other data."
        elif (off := ruler.compare(t, base)) > ruler.exact:
            what = ruler.words(off, t, base)
        else:
            continue
        gone = lost(_forgotten(base, t, k))
        return f"a second one changes the result (tried after steps {c} and {d}). " + \
            f"Not restored: {gone}. " * bool(gone) + what
    return f"stopping again after step {min(errors)} ends in an error: {errors[min(errors)]}" if errors else ""


def _data_after(subject, whole, runs, tmp, k):
    """Whether restarted runs go on with the right data: a status, a text, and the steps after which they get other data than the
    uninterrupted run, although not in a way that does harm."""
    found, fixed = compare_data(whole, {c: t for c, t in runs.items() if not t.error}), set()
    if subject.replays and any(kind not in ("order", "drawn") for kind, *_ in found.values()):
        # Perhaps they only come from other random numbers. Then those of the uninterrupted run make them the same.
        right = {c: subject.run(Plan(load=(f"{tmp}/a", c), random=whole.random[c])) for c in found}
        fixed = {c for c, t in right.items() if not t.error and not other_batch(whole, t)}
    wrong = {c: x for c, x in found.items() if x[0] in ("again", "ahead") or x[0] == "twice" and c not in fixed}
    if wrong:
        if subject.starts_over and not set(subject.ends) & set(wrong):
            return "note", subject.starts_over, [*found]
        seed, rarely = set(wrong) <= fixed, len(checkpoints(f"{tmp}/a")) < whole.last
        text, gone = _wrong_data(wrong, sorted(runs), k, seed, rarely), lost(_forgotten(whole, runs[min(wrong)], k))
        if seed and rarely:
            return "note", text + " If an epoch ends there, that does little harm.", [*found]
        return "FAIL", text + f" Also not restored: {gone}." * bool(gone), [*found]
    kinds, about = {kind for c, (kind, *_) in found.items() if c not in fixed}, ""
    if "new" in kinds:
        return "note", "A restarted training goes on with other data than the uninterrupted one, and I can't tell if that does " \
                       "harm. It is fine if there is no end to them, as in reinforcement learning or with random pieces of a " \
                       "text, or if only their random changes are others, such as masks or augmentation. If you shuffle a fixed " \
                       "set, a restart has to skip what was used. I can tell if the run goes through a small set twice.", [*found]
    if "order" in kinds:
        about = "The data come in another order, but nothing comes more often than it should. That does no harm."
    elif kinds:
        about = "The data are drawn at random, so some come several times anyway, and a restart draws others. That does no harm."
    elif fixed:
        about = "The data aren't quite the same, because the checkpoint doesn't keep the random numbers, but that does no harm."
    return "ok", about, [*found]


def _without_effect(base, saved, t, k):
    """What a restart doesn't bring back although the weights come out right, if it is still missing one step later. Left out are
    things that differ between any two runs, such as times, and lists of numbers, such as all losses so far."""
    c, gone = t.first, _forgotten(saved, t, k)
    later, always = (differing(x, y, 1e-6) for x, y in ((saved.at(c + 1), t.at(c + 1)), (base.at(c), saved.at(c))))
    return {q: v for q, v in gone.items() if q in later and q not in always
            and not (v[0] == "counter" and any(np.ndim(x) for x in v[1:]))}


def _wrong_data(data, cuts, k, seed, rarely):
    """`seed`: the data would be right with the right random numbers. `rarely`: there is no checkpoint after every step."""
    c = min(data)
    (_, s, was), text = data[c], f"Restarting goes on with the wrong data {when(sorted(data), cuts, k)}. "
    over = (len(data) > 1 or rarely) and all(was == 1 for *_, was in data.values())
    if seed and over:
        return text + "All random numbers start from the same seed again, so it gets the data of the first steps once more, in " \
                      "the same order and with the same random changes. Save their state, or let the seed depend on the step or " \
                      "the epoch."
    if over:
        return text + "It starts over with the first batch, so some data is used twice and some never." + \
            " If an epoch ends there, it is the same order with the same random changes once more: seed them with the number of " \
            "the epoch as well." * rarely
    if was and was > s:
        left = f"{was - s} batches in between are" if was - s > 1 else "batch in between is"
        return text + f"Stopped after step {c}, it goes on with the batch of step {was}, so the {left} never used."
    if was:
        return text + f"Stopped after step {c}, it trains on the batch of step {was} where the batch of step {s} should come, so " \
                      "some data is used twice and some never."
    return text + f"Stopped after step {c}, it trains on a batch at step {s} that the uninterrupted training never sees. The " \
                  "order is drawn anew, so some data is used twice and some never."


def _later(whole, t):
    """What goes another way first, apart from the weights, although everything was there right after loading."""
    for s in range(t.first + 1, min(t.last, whole.last) + 1):
        if diff := differing(whole.at(s), t.at(s), 1e-6):
            steering = {q: v for q, v in diff.items() if v[0] in ("lr", "schedule", "scaler", "mode")}
            return f", but at step {s} the {lost(steering)} no longer. " if steering else ""
    return ""


def _forgotten(whole, t, k, kept=()):
    """What is different right after loading. Not counted are gradients that have been used, except for weights that keep them,
    and results of the last step."""
    c = t.first
    gone = {q: v for q, v in differing(whole.at(c), t.start, 1e-6).items() if v[0] != "data"
            and (v[0] != "grads" or c % k or q.removesuffix(".grad") in kept)}
    later = differing(whole.at(c + 1), t.at(c + 1), 1e-6) if t.last > c else {}
    if "data" in later:                                                                # then the results differ anyway
        later = {}
    return {q: v for q, v in gone.items() if v[0] not in ("other", "counter") or q in whole.start or q in later}


def _evaluating(subject, base, ruler):
    subject.can_evaluate()
    t, about = subject.run(Plan(evaluate=True)), ""
    if other_batch(base, t):
        about = "Evaluating changes which data comes next, because it draws from the same random numbers."
        if not subject.replays:
            return "note", about
        if other_batch(base, apart := subject.run(Plan(evaluate=True, apart=True))):
            drawn = [q for q, (kind, old, _) in apart.touched.items() if kind == "random" or is_key(old)]
            if not drawn and (what := taken_away(base, apart)):
                return "FAIL", f"evaluate() uses up the data of the training. {what}"
            source = listed(drawn) or "generator or iterator"
            about = f"Evaluating changes which data comes next, because both use the same {source}."
        t = subject.run(Plan(evaluate=True, **ruler.fixed))
        about += " With the same data it changes nothing."
    if t.error:
        return "FAIL", f"Evaluating during training stops with an error: {t.error}"
    states = base.start, *base.after                   # what only evaluate() writes, such as a copy of the best model, may differ
    idle = {q for q, v in base.start.items() if v.kind in ("average", "buffers", "other", "counter")
            and all(q in x and np.array_equal(x[q].value, v.value) for x in states)}
    trained = {q for x in states for q in x} - idle
    base, t = (replace(run, after=[{q: v for q, v in x.items() if q in trained} for x in run.after],
                       touched={q: v for q, v in run.touched.items() if q in trained}) for run in (base, t))
    off = ruler.compare(t, base)
    changed = {q for x, y in zip(base.after, t.after) for q, v in differing(x, y, 0).items() if v[0] in MODEL}
    if off <= ruler.exact or changed <= t.anew:        # such as the batch norm of averaged weights
        status, text = _score(t.scores, ruler)
        return ("note", about) if about and status == "ok" else (status, text)
    if ruler.compare(t, base, kinds=WEIGHTS) <= ruler.exact:
        return "FAIL", "Evaluating changes the model. " + ruler.words(off, t, base) + " Is it in training mode while you evaluate?"
    s = next(s for s in range(base.first + 1, t.last + 1) if ruler.off(t.at(s), base.at(s)) > ruler.exact)
    left = lost(t.touched or {q: v for q, v in differing(base.at(s), t.at(s), 1e-6).items()
                              if v[0] in ("mode", "lr", "schedule", "buffers")})
    return "FAIL", "Evaluating after a step changes the training that follows. " + \
        (f"Afterwards something is left different: {left}. " if left else "") + ruler.words(off, t, base)


def _score(scores, ruler):
    """Whether the score of a model depends on dropout, going by what `runs.ask` got to hear."""
    def differ(x, y):
        return next(((a, b) for a, b in zip(x, y) if a == a and not math.isclose(a, b, rel_tol=1e-6)), None)
    (one, again, other, without), fine = scores, "Evaluating in between doesn't change the training."
    if not one or len({*map(len, scores)}) > 1 or differ(one, again):
        return "ok", fine + f" But I can't tell if dropout is off while you evaluate, because evaluate() returns " \
                            f"{'other numbers every time' if one else 'no number'}." * ruler.random
    if pair := differ(other, without):
        return "FAIL", "Dropout is still on while you evaluate: evaluate() returns {:.6g} for a model and {:.6g} for the same " \
                       "model without dropout. Is model.eval() missing, or does a layer ignore it?".format(*pair)
    if pair := differ(one, other):
        return "note", fine + " But evaluate() returns {:.6g} or {:.6g} for the same model, depending on the random numbers. " \
                              "That is fine if it picks its data at random. If not, is model.eval() missing?".format(*pair)
    return "ok", fine


def _order(subject, base, ruler):
    k, n = subject.window, subject.steps
    if k < 2:
        raise Skip()
    between = _same_rhythm(base, k)
    windows = [range(w, min(w + k, n)) for w in range(0, n, k)]
    changing, held = _busy_layers(subject, base)
    quiet = {**ruler.without_dropout(subject), **({"hold": changing} if held else {})}
    base = subject.run(Plan(**quiet)) if quiet else base

    def ordered(order):
        return subject.run(Plan(order=tuple(i for w in windows for i in order(w)), **quiet))

    def off(t):
        return ruler.compare(t, base, [(s, s) for s in range(k, n + 1, k)], WEIGHTS)
    t = ordered(reversed)
    if t.error:
        return "note", f"With the small batches in another order the training stops with an error: {t.error}"
    backwards = off(t)
    if ruler.alike(backwards):
        return "ok", "The order of the small batches inside one update doesn't matter." + ruler.within()
    if off(ordered(lambda w: [w[-1], *w[1:]])) == 0:
        return "FAIL", f"The first of the {k} small batches of an update has no effect at all, as if it was thrown away. " + \
            ruler.words(backwards)
    text = "The same small batches in another order, inside the same update, give another result. " + ruler.words(backwards)
    changing = frozenset(q for q, v in base.at(2).items() if v.kind in ("other", "buffers") and v.value.size > 1
                         and q in base.at(1) and not np.array_equal(v.value, base.at(1)[q].value))
    if changing:
        wiped = subject.run(Plan(wipe=changing, **quiet))
        if not wiped.error and ruler.compare(wiped, base) > ruler.limit:                               # and not just a result
            ruler.alone = f"this training carries {listed(sorted(changing))} over from one batch to the next"
            return "note", f"{text} T{ruler.alone[1:]}. If that is meant, as in a recurrent network that reads a long text, it " \
                           "has to be so."
    losses = base.losses[:k] + t.losses[:k][::-1]                       # nothing is updated before the last of these batches
    if not between and None not in losses and not np.allclose(losses[:k], losses[k:], rtol=1e-6):
        ruler.alone = "the loss of a batch depends on its place among the others, even before the first update"
        raise Skip(f"{ruler.alone}, as with noise that is drawn from the number of the batch. So I can't compare")
    if None in losses:
        text += " Is there noise that depends on the number of the batch? Let step() return the loss, then I can tell."
    return ruler.bad(backwards), text


def _busy_layers(subject, base):
    """Buffers that change in every pass, such as those of batch norm, and the PyTorch layers that can be held still to stop it."""
    changing = frozenset(q for q, v in base.start.items() if v.kind == "buffers"
                         and v.value.tobytes() != base.after[-1][q].value.tobytes())
    return changing, sorted({type(m).__name__.lstrip("_") for m in owners(subject.example(), changing)}) if changing else []


def _accumulation(subject, base, ruler, order_matters):
    k = subject.accumulate
    if k < 2:
        raise Skip()
    if ruler.alone:
        raise Skip(f"{ruler.alone}, so small batches can't match one big batch")
    between = _same_rhythm(base, subject.window)
    quiet, aside = ruler.without_dropout(subject), ""
    changing, held = _busy_layers(subject, base)
    if changing and not held:
        raise Skip(f"{listed(sorted(changing))} change in every pass, so small batches can't match one big batch")
    if held:
        quiet, aside = {**quiet, "hold": changing}, f", with {listed(held)} held still"
    a, b, pairs = subject.accumulated_and_whole(**quiet)
    if a.error or b.error:
        return "note", f"Comparing with one big batch stops with an error: {a.error or b.error}"
    if b.last > len(pairs):
        return "FAIL", f"With {k} small batches per update the training ends after {a.last} updates, although the same data make " \
                       f"{b.last} when they come in big batches. So it stops too early, and leaves some of the data out."
    off = ruler.compare(a, b, pairs, WEIGHTS)
    factor = _factor(a, b, pairs, ruler)
    if factor is None and ruler.alike(off):
        if not ruler.alike(off := ruler.compare(a, b, pairs, AVERAGES)):
            names = [q for q, v in differing(a.at(pairs[-1][0]), b.at(pairs[-1][1]), 1e-6).items() if v[0] == "average"]
            return ruler.bad(off), f"{k} small batches give the same weights as one big batch{aside}, but not the same average " \
                                   f"of the weights ({listed(names, 2)}): it ends up off by {percent(off)} of the distance " \
                                   "training moved the weights. Is it updated with every small batch?"
        return "ok", f"{k} small batches give the same update as one big batch{aside}." + ruler.within()
    if off <= ruler.limit:
        return "note", f"With {k} small batches the gradients come out {times(factor)}. That is fine if you correct them " \
                       "yourself before the update. If not, the weights only don't show it because the optimizer or its clipping " \
                       "evens it out here, or because they hardly move. With other settings they will, and a limit for clipping " \
                       "doesn't mean what it says."
    text = f"{k} small batches don't give the same update as one big batch with the same data{aside}. "
    start = 1 if _apart(*_gradients(a, b, pairs), ruler) else \
        next(u for u, (i, j) in enumerate(pairs, 1) if ruler.off(a.at(i), b.at(j), WEIGHTS) > ruler.limit)
    alike = None
    if factor is None and start == 1:
        try:                                             # the same small batch k times: every batch counts the same
            c, d, pairs = subject.accumulated_and_whole(subject.repeated(), **quiet)
            if not (c.error or d.error):
                alike = ruler.compare(c, d, pairs, WEIGHTS) <= ruler.limit
                factor = None if alike and order_matters else _factor(c, d, pairs, ruler)
        except (Skip, TypeError):
            pass
    if rates := _rates(a, b, pairs):
        text += "The learning rate isn't the same either: {:.3g} and {:.3g} after update {}. Does the schedule count batches, or " \
                "updates? ".format(*rates)
    elif factor is not None:
        text += f"The gradients come out {times(factor)}. "
    elif between:
        text += f"The weights already change after batch {between[0]}, when no update is due yet. So something is done with " \
                "every small batch that should be done once per update, for example weight decay. "
    elif start > 1:
        text += f"The first {f'{start - 1} updates are' if start > 2 else 'update is'} the same, and only then they differ. So " \
                "either something of the earlier batches is left over, or something is counted in batches instead of updates. "
    elif alike and order_matters:
        text += "They do match when all small batches are the same, and their order matters. So something is done to each small " \
                "batch on its own, for example clipping, or only the last one's loss is used. "
    elif alike:
        text += "They do match when all small batches are the same. So either they aren't weighed right, and one with few " \
                "examples or tokens counts as much as one with many, or each one is changed on its own, for example clipped, or " \
                "the loss compares the examples of a batch with each other. "
    elif getattr(subject, "merge", None) is merge_batches:
        text += "I join batches along their first dimension. If the examples are along another one, pass merge=your_function. "
    return ruler.bad(off), text + ruler.words(off)


def _gradients(a, b, pairs):
    """The gradients of the first update in both runs, or what the optimizer made of them."""
    i, j = pairs[0]
    x, y = a.gradients[i - 1:i], b.gradients[j - 1:j]
    return (x[0], y[0]) if any(x) and any(y) else (dict(memory(a.at(i))), dict(memory(b.at(j))))


def _apart(x, y, ruler):
    """Whether these gradients differ. Adam makes steps of the same size from all of them at first, so the weights don't show it."""
    off, size = (math.sqrt(sum(float(np.sum(np.square(v, dtype=np.float64))) for v in z)) for z in
                 ([x[q] - y[q] for q in x if q in y and x[q].shape == y[q].shape], y.values()))
    return off > (0.1 if ruler.rough else 1e-3) * size


def _factor(a, b, pairs, ruler):
    """By what factor the gradients differ at the first update, if it is one factor for all of them."""
    x, y = _gradients(a, b, pairs)
    return ratio(x.items(), y.items(), ruler.rough)


def _rates(a, b, pairs):
    """Two different learning rates after the same update, and which update it was."""
    for update, (i, j) in enumerate(pairs, 1):
        for q, v in a.at(i).items():
            if v.kind == "lr" and q in b.at(j) and not np.allclose(v.value, b.at(j)[q].value, rtol=1e-5):
                return float(v.value.max()), float(b.at(j)[q].value.max()), update


def _broken(subject, base, ruler):
    """One batch whose gradients are NaN: it may be skipped, but it must not destroy or freeze the training."""
    k, n = subject.window, subject.steps
    if n < 2 * k + 1:
        raise Skip("give me more batches")
    note = ""
    for p in sorted({0, k, 2 * k - 1}):
        t, w = subject.run(Plan(bad=p)), p // k * k
        if nan := _stays(base, t):                     # is that only so because the inputs were NaN as well?
            text = "One batch with NaN among its inputs is skipped, and the loss looks fine again, but NaN stays in " \
                   f"{listed(nan)} for good. The model is broken as soon as these are used, usually when you evaluate it. " \
                   "Skipping the update, as a gradient scaler does, isn't enough for that."
            try:
                t = subject.run(Plan(bad=p, bad_inputs=False))
            except Skip:
                if not _frozen(base, t, w + k):
                    return "note", text
            note = note or text * (not _stays(base, t))
        if t.ours:
            raise t.cause
        if t.error:
            return "ok", f"A batch with NaN gradients stops the training with an error: {t.error}"
        end = t.after[-1]
        if not finite(end):
            if finite(t.at(w + k)) and _still(t.at(w), t.at(w + k)) - _still(base.at(w), base.at(w + k)):
                s = next(s for s in range(w + k, n + 1) if not finite(t.at(s)))
                return "FAIL", f"A batch with NaN gradients (step {p + 1}) is skipped, but at step {s} the weights turn into NaN " \
                               "all the same. So it left NaN, or memory that was never filled, in the optimizer."
            text = "One batch with NaN gradients turns the weights into NaN"
            if (later := t.losses[w + k:]) and all(x is not None and math.isfinite(x) for x in later):
                return "FAIL", text + f", and the loss still looks fine ({later[-1]:.4g}), so you wouldn't notice."
            return ("note", text + ", and the log hides it by showing a loss of 0. logging_nan_inf_filter=False turns that off.") \
                if subject.log_hides_nan else ("ok", text + ", but you would notice: the loss is NaN too.")
        left = {q: v for q, v in spoiled(base.after[-1], end).items() if v[0] != "grads"}
        if frozen := _frozen(base, t, w + k):
            m = sum(v.kind == "weights" for v in end.values())
            many = "all" if len(frozen) == m else f"{len(frozen)} of {m}"
            return "FAIL", f"One batch with NaN gradients (step {p + 1}) stops {many} weight tensors from ever changing again. " \
                           "There is no error, no NaN in the weights and a normal looking loss, although all later batches are " \
                           "fine." + (f" NaN stays in the {lost(left)}." if left else "")
        if nan := _stays(base, t):
            return "FAIL", "One batch with NaN gradients is skipped, and the loss looks fine again, but NaN stays in " \
                           f"{listed(nan)} for good. The model is broken as soon as these are used, usually when you evaluate it."
        try:
            note = note or _trace_of(subject, ruler, t, p, w, k, n)
        except Skip:
            pass
    return ("note", note) if note else ("ok", "A batch with NaN gradients is skipped, and training goes on without it.")


def _stays(base, t):
    """Buffers and averages of the weights that end as NaN, although the weights themselves are fine."""
    if t.error or not finite(t.after[-1]):
        return []
    return [q for q, v in spoiled(base.after[-1], t.after[-1]).items() if v[0] in ("buffers", "average")]


def _still(a, b):
    """The weights that are exactly the same in two states."""
    return {q for q, v in a.items() if v.kind == "weights" and np.array_equal(v.value, b[q].value)}


def _frozen(base, t, s):
    """The weights that don't change any more after step s, although they do in the usual run."""
    return set() if t.error else _still(t.at(s), t.after[-1]) - _still(base.at(s), base.after[-1])


def _trace_of(subject, ruler, t, p, w, k, n):
    """What a skipped batch still changes, compared with a training that never had it."""
    without = subject.run(Plan(order=tuple(i for i in range(n) if not w <= i < w + k)))
    later = [(s, s - k) for s in range(w + k, n + 1)]
    if ruler.compare(t, without, later) <= ruler.limit:
        return f"One broken batch throws away the {k - 1} good ones collected for the same update." if k > 1 else ""
    if ruler.compare(t, subject.run(Plan(bad=p, bad_value=0.0))) <= ruler.limit:
        return ""
    s = next(s for s, r in later if ruler.off(t.at(s), without.at(r)) > ruler.limit)
    rest = differing(without.at(s - 1 - k), t.at(s - 1), 1e-5) if s - 1 - k >= 0 else {}
    rest = {q: v for q, v in rest.items() if v[0] in ("lr", "schedule", "optimizer")}
    return "A broken batch is skipped, but not without a trace: the training that follows isn't the one without this " \
           "batch" + (f" ({lost(rest)})" if rest else "") + "."


def _longer(subject, base):
    n = subject.steps
    t = subject.run(Plan(order=tuple(range(n)) * 2))
    if t.error:
        return "note", f"Training longer than planned stops with an error: {t.error}"
    for s in range(n + 1, 2 * n + 1):
        if not finite(t.at(s)):
            return "FAIL", f"Going on after the planned {n} steps turns the weights into NaN at step {s}."
    for name in [q for q, v in t.after[0].items() if v.kind == "lr" and q in t.after[-1]]:
        lr = [float(np.mean(t.at(s)[name].value)) for s in range(1, 2 * n + 1)]
        end, top, later = lr[n - 1], max(lr[:n]), max(lr[n:])
        if min(lr[n:]) < 0 <= min(lr[:n]):
            s = next(s for s in range(n, 2 * n) if lr[s] < 0)
            return "FAIL", "If you train longer than planned, the learning rate falls below zero: " \
                           f"{lr[s]:.3g} at step {s + 1}. From there on every update makes the loss worse."
        if end < 0.5 * top and later > max(1.5 * end, 0.1 * top):
            return "note", f"If you train longer than planned, the learning rate goes up again: {end:.3g} at step {n}, " \
                           f"{later:.3g} at step {n + 1 + int(np.argmax(lr[n:]))}."
    return "ok", "Training longer than planned works."


def _best(subject):
    """Trainers that promise to give back the best model: is it, if the best evaluation came at a step that isn't saved?"""
    every, got, last = subject.best_model()
    if got == last:
        return "FAIL", "If the best evaluation falls on a step that isn't saved, load_best_model_at_end gives back an older " \
                       "checkpoint or the last model instead of the best one, and says nothing. You evaluate " \
                       f"{every} times as often as you save. Save as often as you evaluate, or set save_strategy=\"best\"."
    return "ok", "load_best_model_at_end gives back the best model" + (" that was saved." if got > 1 else ".")


def _only_backward(a, b, k, ruler):
    """Whether two runs agree on the loss of all batches up to the first update, but not on this update."""
    x, y = a.losses[:k], b.losses[:k]
    return len(x) == len(y) == k and None not in x + y and np.allclose(x, y, rtol=1e-6) and \
        ruler.off(a.at(k), b.at(k), WEIGHTS) > ruler.limit


def _in_both(*runs):
    """Two runs without the averages and buffers that only one of them has: a setting may add some and change nothing else."""
    both = set.intersection(*(set(t.start).union(*t.after) for t in runs))
    lean = [[{q: v for q, v in state.items() if v.kind not in ("average", "buffers") or q in both} for state in (t.start, *t.after)]
            for t in runs]
    return [replace(t, start=start, after=after) for t, (start, *after) in zip(runs, lean)]


def _setting(subject, base, ruler, change, same):
    label = ", ".join(f"{k}={v}" for k, v in change.items())
    own = {"own": True} if subject.saving & set(change) else {}
    base = subject.run(Plan(**own)) if own else base
    t = subject.run(Plan(change=change, **own))
    if t.error:
        return "FAIL", f"With {label} the training stops with an error: {t.error}"
    if other := {q for q, v in base.start.items() if v.kind == "weights"} ^ {q for q, v in t.start.items() if v.kind == "weights"}:
        return ("note", f"With {label} the training has other weights than without ({listed(sorted(other))}), so I can't compare "
                        "the two.") if same else ("ok", f"{label} changes which weights there are.")
    if t.last != base.last:
        return ("FAIL", f"{label} must not change the result, but it does: the training makes {t.last} steps instead of "
                        f"{base.last}.") if same else ("ok", f"{label} changes how long the training runs.")
    if same:
        base, t = _in_both(base, t)
    off, limit, but = ruler.compare(t, base), ruler.limit, ""
    if not same and off <= 10 * ruler.again:
        return "FAIL", f"{label} has no effect at all in {base.last} steps: the weights are the same" + \
            (", bit for bit." if off == 0 else " as in a second run without it.")
    if same and t.eps > base.eps:                      # it computes with coarser numbers, which have their own rounding
        limit = max(limit, 2 * ruler.compare(subject.run(Plan(change=change, nudge=t.eps, **own)), t))
    if ruler.off(t.start, base.start, WEIGHTS) > limit:
        names = [q for q, v in differing(base.start, t.start, 1e-6).items() if v[0] == "weights"]
        return "note", f"With {label} the training already starts from other weights ({listed(names)}), so I can't tell what " \
                       "else it does. If they are drawn at random, set the seed right before the model is built. If they are " \
                       "loaded, look there."
    if not same:
        return "ok", f"{label} changes the result."
    if ruler.random and off > limit:                   # perhaps it only draws other random numbers
        modes = ((s, {q: v for q, v in differing(base.at(s), t.at(s), 0).items() if v[0] == "mode"})
                 for s in range(base.first + 1, base.last + 1))
        s, modes = next((x for x in modes if x[1]), (0, {}))
        quiet, but = ruler.without_dropout(subject), " with dropout switched off"
        backward = _only_backward(base, t, subject.window, ruler)
        base, t = _in_both(subject.run(Plan(**quiet, **own)), subject.run(Plan(change=change, **quiet, **own)))
        if ruler.alike(ruler.compare(t, base), limit) and modes:
            return ruler.bad(off), f"{label} must not change the result, but it does: after step {s} only one of the two runs is " \
                                   f"still in training mode ({listed(list(modes))}), so the other one goes on without dropout. " + \
                ruler.words(off)
        if ruler.alike(quiet_off := ruler.compare(t, base), limit) and backward:
            return ruler.bad(off), f"{label} must not change the result, but it does: the loss is the same, but its gradients " \
                                   "aren't, except with dropout switched off. So dropout draws other random numbers when the " \
                                   "gradients are computed, as in gradient checkpointing without preserve_rng_state. " + \
                ruler.words(off)
        off = quiet_off
    if ruler.alike(off, limit):
        return "ok", f"{label} gives the same weights{but}." + ruler.within(limit)
    s, why = next(s for s in range(base.first + 1, min(t.last, base.last) + 1) if ruler.off(t.at(s), base.at(s)) > limit), ""
    if other := other_batch(base, t):
        why = "The two runs don't get the same data: step {} has {}. ".format(other[0], f"the batch of step {other[1]}" if other[1]
                                                                             else "a batch that the other run never sees")
    return ruler.bad(off), f"{label} must not change the result, but it does, from step {s} on. {why}" + ruler.words(off, t, base)
