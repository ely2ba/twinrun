"""The report, and turning measurements into plain words."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .state import KINDS


@dataclass
class Result:
    check: str
    status: str           # "ok", "FAIL", "note", "skip", or "error" if twinrun itself broke down
    text: str


@dataclass
class Report:
    results: list[Result] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)      # checks that don't apply to this training
    later: list[str] = field(default_factory=list)         # checks that make no sense before the problems found are solved
    runs: int = 0
    seconds: float = 0.0

    @property
    def failed(self) -> list[Result]:
        return [r for r in self.results if r.status == "FAIL"]

    @property
    def ok(self) -> bool:
        return not self.failed and not self.broken

    @property
    def broken(self) -> list[str]:
        return [r.check for r in self.results if r.status == "error"]

    def __getitem__(self, check) -> Result:
        """The result of this check, and the worst one if it was made with several settings."""
        found = [r for r in self.results if r.check == check]
        if not found:
            raise KeyError(f"{check!r} isn't in this report, only {listed([r.check for r in self.results], 99)}")
        return min(found, key=lambda r: ("FAIL", "error", "note", "skip", "ok").index(r.status))

    def __str__(self):
        lines = []
        for r in self.results:
            body = wrap(r.text, 72)
            lines += [f"  {r.status:<5} {r.check:<15} {body[0]}"] + [" " * 24 + x for x in body[1:]]
        n, notes = len(self.failed), sum(r.status == "note" for r in self.results)
        end = f"{n} problem{'s' * (n > 1)} found" if n else "No silent problem found"
        end += f", but {notes} note{'s' * (notes > 1)} to read" * (notes > 0 and not n and not self.broken)
        end += f", but twinrun couldn't finish {listed(self.broken, 9)}" if self.broken else ""
        rest = f" Fix {'this' if n < 2 else 'these'} first, then I can test {listed(self.later, 9)}." if self.later else ""
        rest += f" Not tested here: {listed(self.left_out, 9)}." if self.left_out else ""
        closing = wrap(f"{end} ({self.runs} runs compared in {self.seconds:.1f} s).{rest}", 94)
        return "\n".join(lines + [""] + ["  " + x for x in closing])

    def raise_if_failed(self):
        """For tests: twinrun.check(...).raise_if_failed()"""
        if not self.ok:
            raise AssertionError(f"twinrun found a problem in this training, or couldn't finish a check:\n\n{self}")


def lost(diff, numbers=False) -> str:
    """The entries that aren't the same any more, by kind. Plain numbers are only mentioned next to others if asked for."""
    groups: dict[str, list[str]] = {}
    for name, (kind, *_) in diff.items():
        short = name.split(" of ")[0] if kind == "optimizer" else name
        names = groups.setdefault(kind, [])
        if short not in names:
            names.append(short)
    if len(groups) > 1 and not numbers:
        groups.pop("counter", None)
    return "; ".join(f"{KINDS[k]} ({listed(groups[k])})" for k in KINDS if k in groups)


def when(cuts, possible, k) -> str:
    """At which of the possible steps something goes wrong, for a training that updates its weights every k steps."""
    if len(cuts) == len(possible) > 1:
        return "wherever you stop"
    if k > 1 and len(cuts) < len(possible):
        if cuts == [c for c in possible if c % k]:
            return f"if you stop in the middle of collecting {k} batches for one update"
        if cuts == [c for c in possible if c % k == 0]:
            return "if you stop right after an update"
    spans: list[str] = []
    for c in cuts:
        if c - 1 not in cuts:
            end = next(e for e in range(c, c + len(cuts)) if e + 1 not in cuts)
            spans += [f"{c} to {end}"] if end - c > 1 else [str(x) for x in range(c, end + 1)]
    return f"if you stop after step{'s' * (len(cuts) > 1)} " + listed(spans)


def times(r) -> str:
    return f"{r:.3g} times too big" if r > 1 else f"{1 / r:.3g} times too small"


def percent(x) -> str:
    x *= 100
    if x >= 10:
        return f"{x:.0f}%"
    digits = max(1, 1 - math.floor(math.log10(x))) if x > 0 else 1
    return f"{x:.{digits}f}%" if x >= 1e-6 else "less than 0.000001%"


def listed(names, most=4) -> str:
    names = [str(x) for x in names]
    if len(names) <= most:
        return ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1]
    return ", ".join(names[:most]) + f" and {len(names) - most} more"


def wrap(text, width) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


def memory(state) -> list[tuple[str, np.ndarray]]:
    """The optimizer's average of the gradients, for libraries where the gradients themselves can't be seen."""
    for word in ("momentum_buffer", "exp_avg", "mu", "trace", "momentum"):
        if found := [(q, v.value) for q, v in state.items() if v.kind == "optimizer" and re.search(rf"(\b|_){word}\b", q)]:
            return found
    return []


def ratio(a, b, rough=False):
    """The factor between two lists of (name, array), if it is one factor for all numbers and not 1. `rough`: they were
    computed in 16 bits, so only the larger numbers can be compared, and not as closely."""
    b, (smallest, rtol) = dict(b), (0.1, 0.1) if rough else (1e-4, 1e-2)
    pairs = [(v, b[q]) for q, v in a if q in b and v.shape == b[q].shape]
    x, y = (np.concatenate([p[i].ravel() for p in pairs] or [np.zeros(0)]) for i in (0, 1))
    big = np.abs(y) > smallest * np.abs(y).max(initial=0)
    if big.sum() > 2:
        r = x[big] / y[big]
        m = float(np.median(r))
        return m if m > 0 and np.allclose(r, m, rtol=rtol) and abs(m - 1) > rtol else None
