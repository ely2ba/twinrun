"""What a training was fed with, and whether a restarted one goes on with the right data."""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from collections.abc import Mapping
from itertools import chain
from operator import eq

import numpy as np

from .state import Item, as_array


# -------------------------------------------------------------------------------------------------- one batch
def fed_with(batch, plan) -> dict[str, Item]:
    """What a step was trained on, as entries of its state. The single examples only matter around restarts."""
    single = examples(batch) if plan.save or plan.load else []
    return {"data": Item("data", np.array([fingerprint(batch)])),
            "examples": Item("data", np.array(single, np.int64).reshape(-1, 3))}


def fingerprint(x) -> int:
    """A number that is the same for the same data."""
    out = 0
    for part in _contents(x):
        out = zlib.crc32(np.ascontiguousarray(part) if isinstance(part, np.ndarray) else part, out)
    return out


def examples(batch) -> list[tuple[int, int, int]]:
    """Three numbers for each example of a batch, whatever other examples come with it: one for exactly this data, one that stays
    the same however far the example is padded, and one for its shape. If the parts of the batch don't all have one entry per
    example, the batch counts as a single one."""
    parts = columns(batch)
    if len({len(x) for x in parts}) != 1:
        return [(fingerprint(batch), fingerprint(batch), 0)]
    return [(fingerprint(row), fingerprint([_unpadded(x) for x in row]), fingerprint(str([np.shape(x) for x in row])))
            for row in zip(*parts)]


def columns(batch, depth=0) -> list:
    """The parts of a batch, each with one entry per example. A number that belongs to the batch as a whole is left out."""
    if isinstance(batch, Mapping):
        mask, parts = as_array(batch.get("attention_mask")), [x for k in sorted(batch, key=str) for x in columns(batch[k], depth)]
        return [np.where(mask, x, 0) if isinstance(x, np.ndarray) and np.shape(mask) == x.shape else x for x in parts]
    if isinstance(batch, (list, tuple)):
        return [batch] if one_per_entry(batch) else [x for part in batch for x in columns(part, depth)]
    a = as_array(batch)
    if a is None and hasattr(batch, "__dict__") and depth < 4:                  # a class of its own, as for graphs
        return columns(vars(batch), depth + 1)
    return [a] if a is not None and a.ndim else []


def one_per_entry(x) -> bool:
    """Whether a list has one entry for each example, such as texts of different length, and not one for all inputs, one for all
    labels and so on."""
    if all(isinstance(y, str) for y in x) or isinstance(x, list) and all(isinstance(y, (int, float)) for y in x):
        return len(x) > 0
    arrays = [[a for a in _contents(y) if isinstance(a, np.ndarray)] for y in x]
    alike = {(type(y), *((a.ndim, a.dtype) for a in parts)) for y, parts in zip(x, arrays)}
    return isinstance(x, list) and len(alike) == 1 and len({a.shape[:1] for parts in arrays for a in parts}) > 1


def _unpadded(x):
    return np.trim_zeros(np.where(x == -100, 0, x).ravel()) if isinstance(x, np.ndarray) and x.ndim else x


def _contents(batch, depth=0) -> list:
    """The arrays in a batch, in a fixed order, and a text for what isn't numeric."""
    if isinstance(batch, Mapping):
        batch = [batch[k] for k in sorted(batch, key=str)]
    if isinstance(batch, (list, tuple)):
        return [a for x in batch for a in _contents(x, depth)]
    a = as_array(batch)
    if a is not None:
        return [a]
    if hasattr(batch, "__dict__") and depth < 4:
        return _contents(vars(batch), depth + 1)
    return [re.sub(" at 0x[0-9a-f]+", "", str(batch)).encode()]


# ------------------------------------------------------------------------------------------------ one run and another
def other_batch(whole, t):
    """Where a run first gets another batch than the uninterrupted one: (step, the step at which the other one gets it)."""
    batch = _batches(whole)
    step = {b: s for s, b in reversed(batch.items())}
    for s, b in _batches(t).items():
        if s in batch and b != batch[s]:
            return s, step.get(b)


def taken_away(whole, t):
    """What it does to a training if every evaluation takes batches out of the training's own iterator, or starts that anew."""
    batch, now, s = _batches(whole), _batches(t), other_batch(whole, t)[0]
    for n in range(1, whole.last - s):                                          # if it takes n each time, which one is next?
        pairs = [(x, batch[due]) for i, x in now.items() if i >= s and (due := i + n * (i - s + 1)) in batch]
        if len(pairs) > 1 and all(x == y for x, y in pairs):
            return f"After it, the training goes on with the batch of step {s + n} instead of step {s}, and what comes in " \
                   "between is never trained on."
    if len(now) - s > 1 and {x for i, x in now.items() if i >= s} == {batch[1]}:
        return "After it, the training starts over with its first batch, so some data is used again and again and some never."


def _batches(trace):
    return {s: trace.at(s)["data"].value.tobytes() for s in range(trace.first + 1, trace.last + 1) if "data" in trace.at(s)}


def compare_data(whole, runs) -> dict:
    """For restarted runs that get other data than the uninterrupted one, by the step they were restarted after: what about it,
    the first step with another batch, and the step at which the uninterrupted run gets that batch, if it ever does.

    again   it goes on with batches from earlier steps
    ahead   it leaves batches out
    twice   examples come again although it isn't their turn, in batches that are put together anew
    order   everything comes as often as it should, only in another order
    drawn   the examples are drawn at random all the time, so others are as good
    new     no way to tell, because there are too few examples that come more than once"""
    other = {c: x[0] for c, t in runs.items() if (x := other_batch(whole, t))}
    if not other:
        return {}
    fed = {c: [state["examples"].value for state in t.after] for c, t in {0: whole, **{c: runs[c] for c in other}}.items()}
    padded = len({x for steps in fed.values() for rows in steps for x in rows[:, 2].tolist()}) > 1
    steps = {c: [tuple(rows[:, int(padded)].tolist()) for rows in steps] for c, steps in fed.items()}
    return judge(steps.pop(0), steps, other)


def judge(whole, after, other) -> dict:
    """`whole`: the examples of each step of the uninterrupted run. `after`: those of the steps after each restart. `other`: the
    first step with another batch."""
    size, moved, out = len(set(chain(*whole))), {}, {}
    for c, s in other.items():                                                  # from which step on would it be the same?
        rest = after[c][s - c - 1:]
        moved[c] = [x for x in range(1, len(whole) + 1) if x != s and all(map(eq, whole[x - 1:], rest))]
    # With few different examples, a batch can be the same by chance. So many of them in a row can't be.
    sure = any(sum(map(len, after[c][s - c - 1:][:len(whole) + 1 - x])) * math.log(max(size, 2)) > 10
               for c, s in other.items() for x in moved[c])
    length, evidence = _epoch(whole)
    if evidence < 5:
        length = 0
    first = Counter(chain(*whole[:length]))

    def too_often(steps):
        """How many examples come more often in a pass over the data than they are in there."""
        return sum(max(0, times - max(first[x], 1)) for x, times in Counter(chain(*steps)).items())
    usual = max(too_often(whole[i:i + length]) for i in range(0, len(whole), length)) if length else 0
    for c, s in other.items():
        was = 1 if 1 in moved[c] else min(moved[c], key=lambda x: abs(x - s), default=None)
        kind = was and sure and ("again" if was < s else "ahead")
        if length:
            start = c - c % length                                              # where the pass began that the restart interrupts
            used, rest = whole[start:c], after[c][:start + length - c]
            extra, in_new_order = too_often(used + rest), sum(map(len, used)) * sum(map(len, rest)) / size
            if extra > usual and (kind or used and extra > in_new_order / 3):
                out[c] = kind or "twice", s, was
            else:
                out[c] = kind if kind == "ahead" and len(used + rest) < length else "order", s, was
        elif any(Counter(chain(*whole[:c], *after[c][:i])) == Counter(chain(*whole[:c + i]))
                 for i in range(s - c, len(after[c]) + 1)):
            out[c] = "order", s, was
        elif kind:
            out[c] = kind, s, was
    rest, kind = [c for c in sorted(after, reverse=True) if c not in out], "new"
    if evidence < 2:                                                            # otherwise a new pass may have begun, who knows
        by_itself = {x for steps in (whole, *(after[c] for c in rest)) for x, times in Counter(chain(*steps)).items() if times > 1}
        if _apart([[whole], *([whole[:c], after[c]] for c in rest)]) > 5:
            kind = "twice"
        elif len(by_itself) > 2:
            kind = "drawn"
    return {c: out.get(c, (kind, s, None)) for c, s in other.items()}


def _epoch(steps):
    """After how many steps a new pass over the data begins, as far as one can tell, and how sure that is."""
    n = len(steps)
    found = {length: _apart([[steps[i:i + length] for i in range(0, n, length)]]) for length in range(1, n)}
    best = max(found, key=found.get, default=0)
    return best, found.get(best, 0)


def _apart(runs) -> float:
    """Each run is a list of stretches, such as the passes over the data, or what comes before and after a restart. How sure is it
    that an example rarely comes twice within a stretch, but does come again in the next one? If all examples were drawn at random,
    a result of x or more would have a chance of about exp(-x)."""
    known, inside, between, pairs_inside, pairs_between = set(), 0, 0, 0, 0
    for stretches in runs:
        before = Counter()
        for stretch in stretches:
            here = Counter()
            for batch in stretch:
                new = batch not in known                                        # two runs can have batches in common
                for x in batch:
                    inside, between = inside + new * here[x], between + new * before[x]
                    here[x] += 1
                n = len(batch)
                pairs_inside += new * n * (here.total() - n + (n - 1) / 2)
                pairs_between += new * n * before.total()
            before += here
        known.update(chain(*stretches))
    if not between:
        return 0
    share, expected = inside / (inside + between), pairs_inside / (pairs_inside + pairs_between)
    if share >= expected:
        return 0
    return inside * math.log(max(share, 1e-9) / expected) + between * math.log((1 - share) / (1 - expected))
