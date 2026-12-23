"""What a training currently holds: weights, half-collected gradients, optimizer memory, learning rate, counters.

`snapshot(training)` walks the attributes of any object and returns {name: Item}. It knows PyTorch modules, optimizers,
schedulers and gradient scalers, Keras models, JAX/NumPy arrays in any nesting, and plain numbers, and it looks into lists,
dicts and the user's own classes. Libraries are only looked at if the training already imported them, so twinrun itself needs
nothing but NumPy.
"""
from __future__ import annotations

import inspect
import random
import re
import sys
import weakref
import zlib
from collections import deque
from dataclasses import dataclass
from functools import cache
from types import FunctionType, MethodType, ModuleType, SimpleNamespace

import numpy as np

# What each kind of entry is called in a report, in the order in which they are mentioned.
KINDS = {
    "weights": "weights",
    "average": "averaged or frozen weights",
    "buffers": "model buffers",
    "grads": "accumulated gradients",
    "optimizer": "optimizer state",
    "lr": "learning rate",
    "scaler": "loss scale",
    "schedule": "learning rate schedule",
    "mode": "training mode",
    "random": "random numbers",
    "other": "other state",
    "counter": "numbers",
}
SKIP_KEYS = {"_get_lr_called_within_step", "verbose", "_is_initial", "foreach", "fused", "capturable", "maximize",
             "differentiable", "decoupled_weight_decay", "amsgrad", "nesterov"}
AVERAGE = re.compile(r"(?i)(^|[^a-z])(ema|swa|avg|shadow|averaged?)([^a-z]|$)")     # what averages of the weights are called
NUMBERS = bool, int, float, np.integer, np.floating
LARGE = weakref.WeakValueDictionary()                                               # see `_copy`


@dataclass
class Item:
    kind: str
    value: np.ndarray
    dtype: str = ""       # how the training itself stores it; `value` has at least 32 bits
    sure: bool = True     # False: `kind` is a guess


def snapshot(training, start=None) -> dict[str, Item]:
    """Everything a training holds right now, copied. `start` is what it held before the first step: an array that wasn't there
    yet is a result, such as the last loss, and no weight."""
    out: dict[str, Item] = {}
    parts = list(_parts(training))
    # What is part of a module is listed there, and not again where the training keeps it a second time.
    seen = {id(x) for m in modules(training, parts) for x in (*m.parameters(), *m.buffers(), *list(m.modules())[1:])}
    trained = in_training(training, parts)
    for name, value in parts:
        _read(name, value, out, seen, parts, trained)
    known = {q for q, v in (start or {}).items() if v.kind == "weights"}
    guess = not known and not any(v.kind == "weights" and v.sure for v in out.values())
    for name, v in out.items():
        if v.kind == "weights" and not v.sure and not guess and name not in known:
            v.kind = "other"
    shapes = {v.value.shape for name, v in out.items() if v.kind == "weights" and v.value.ndim and not AVERAGE.search(name)}
    averages = {}
    for name, v in out.items():
        if v.kind in ("weights", "other") and v.value.shape in shapes and AVERAGE.search(name):
            parts = [name[:m.start()] for m in re.finditer(r"[.\[]", name)] + [name]                # "ema" for ema.shadow.weight
            averages.setdefault(next(filter(AVERAGE.search, parts)), []).append(v)
    for group in averages.values():                    # a few numbers that a script averages for its log only look like a bias
        whole = max(v.value.ndim for v in group) > 1 or max(map(len, shapes)) < 2
        for v in group:
            v.kind = "average" if whole else v.kind if v.sure else "other"
    return out


def modules(training, parts=None) -> list:
    """The PyTorch modules a training holds (without modules inside other modules)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return []
    found = [_inner(v) for _, v in parts or _parts(training) if isinstance(v, torch.nn.Module) and not _is_keras(v)]
    inner = {id(m) for f in found for m in f.modules() if m is not f}
    unique = {id(f): f for f in found if id(f) not in inner}
    return list(unique.values())


def torch_weights(training, parts=None) -> list:
    """All PyTorch weights: the parameters of its modules, and plain tensors that want gradients."""
    torch, parts = sys.modules.get("torch"), parts or list(_parts(training))
    if torch is None:
        return []
    plain = [v for _, v in parts if isinstance(v, torch.Tensor)]
    every = {id(p): p for p in [*(p for m in modules(training, parts) for p in m.parameters()), *plain]}
    return [p for p in every.values() if p.requires_grad and p.is_leaf and not torch.nn.parameter.is_lazy(p)]


def in_training(training, parts=None) -> set | None:
    """Which PyTorch weights are in the hands of an optimizer, by id. None if it holds nothing of what the training holds."""
    parts = parts or list(_parts(training))
    found = {id(p) for _, v in parts if _looks_like_optimizer(v) for group in v.param_groups for p in group.get("params", ())}
    return found if any(id(p) in found for p in torch_weights(training, parts)) else None


def keras_models(training) -> list:
    return [v for _, v in _parts(training) if _is_keras(v)]


def nudge(training, size: float):
    """Move every weight by this share of its size, up or down at random."""
    rng, jax = np.random.default_rng(12345), sys.modules.get("jax")

    def factor(shape):
        return np.asarray(1 + size * rng.choice([-1.0, 1.0], size=tuple(shape)))

    def moved(name, x):
        return x * jax.numpy.asarray(factor(x.shape), dtype=x.dtype) if jax.numpy.issubdtype(x.dtype, jax.numpy.floating) else x
    for p in torch_weights(training):
        p.data.mul_(sys.modules["torch"].from_numpy(factor(p.shape)).to(p.device, p.dtype))
    for m in keras_models(training):
        for v in m.trainable_variables:
            a = np.asarray(_keras_value(v))
            v.assign((a * factor(a.shape)).astype(a.dtype))
    _change_jax(training, moved)


def _change_jax(training, change):
    """Puts change(name, x) in place of every JAX array x that a training holds."""
    jax = sys.modules.get("jax")
    for prefix, holder in [("", training), *((f"{k}.", v) for k, v in _parts(training) if _open(v))] if jax is not None else []:
        for k, value in _attributes(holder).items():
            if _jax_leaves(value):
                name = prefix + k.lstrip("_")
                setattr(holder, k, jax.tree_util.tree_map_with_path(
                    lambda path, x: change(name + _below(path), x) if isinstance(x, jax.Array) else x, value))


def other_random_numbers(training):
    """The random numbers that a training keeps for itself, in generators and in the keys of JAX, go on differently from here."""
    torch, jax = sys.modules.get("torch"), sys.modules.get("jax")
    for _, v in _parts(training):
        if torch is not None and isinstance(v, torch.Generator):
            torch.rand(1, generator=v, device=v.device)
        elif isinstance(v, (np.random.Generator, np.random.RandomState, random.Random)):
            v.random()

    def other(name, x):
        if jax.numpy.issubdtype(x.dtype, jax.dtypes.prng_key):
            return jax.random.wrap_key_data(jax.random.key_data(x) ^ 1, impl=jax.random.key_impl(x))
        return x ^ 1 if is_key(x) else x
    _change_jax(training, other)


def is_key(x) -> bool:
    """Whether an array is a key for random numbers, as jax.random.PRNGKey makes them."""
    return getattr(x, "dtype", None) == np.uint32 and x.shape[-1:] == (2,)


def wipe(training, names):
    """Sets these arrays to zero."""
    torch = sys.modules.get("torch")
    if names:
        _change_jax(training, lambda name, x: x * 0 if name in names else x)
    for name, v in _parts(training) if names else ():
        for k, x in v.named_buffers() if torch is not None and isinstance(v, torch.nn.Module) else [("", v)]:
            if _plain(f"{name}.{k}".rstrip(".")) in names and isinstance(x, (np.ndarray, *([torch.Tensor] if torch else []))):
                x.data.zero_() if hasattr(x, "data") and hasattr(x.data, "zero_") else x.fill(0)


def reseed(training, seed: int):
    """Keras layers such as Dropout carry their own random state inside the model."""
    for m in keras_models(training):
        for v in m.variables:
            if "seed_generator_state" in getattr(v, "path", ""):
                v.assign(np.array([seed % 2**31, 0], dtype=str(v.dtype)))


def rounding(training) -> float:
    """One rounding step, as a share of the number, in the coarsest format this training stores or computes in."""
    jax, eps = sys.modules.get("jax"), 2.0 ** -23
    for m in keras_models(training):
        for layer in m.layers:
            eps = max(eps, {"float16": 2.0 ** -10, "bfloat16": 2.0 ** -7}.get(str(getattr(layer, "compute_dtype", "")), eps))
    for _, value in _parts(training) if jax is not None else ():
        for x in _jax_leaves(value):
            if jax.numpy.issubdtype(x.dtype, jax.numpy.floating):
                eps = max(eps, float(jax.numpy.finfo(x.dtype).eps))
    return eps


# ------------------------------------------------------------------------------------------------------ the walk
def _is_keras(x) -> bool:
    keras = sys.modules.get("keras")                   # on the PyTorch backend its models are PyTorch modules as well
    return keras is not None and hasattr(keras, "Model") and isinstance(x, keras.Model)


def _parts(training):
    """(name, value) of everything a training holds, and of everything inside. If it has a method `state()` that returns a dict,
    as for what it only keeps in a closure, that belongs to it as well."""
    torch, state, seen = sys.modules.get("torch"), getattr(training, "state", None), {id(training)}
    model = torch is not None and isinstance(training, torch.nn.Module)                              # one with a step() method
    for name, v in [("model", training)] if model else _attributes(training).items():
        yield from _walk(name.lstrip("_"), v, set() if model else seen)
    state = state() if inspect.ismethod(state) and not inspect.signature(state).parameters else None
    for name, v in state.items() if isinstance(state, dict) else ():
        yield from _walk(str(name), v, set())


def _attributes(v) -> dict:
    """What an object holds, also if its class names its attributes in `__slots__`."""
    slots = [x for kind in type(v).__mro__ for x in np.atleast_1d(vars(kind).get("__slots__", [])).tolist() if x[:2] != "__"]
    return {**{x: getattr(v, x) for x in slots if hasattr(v, x)}, **getattr(v, "__dict__", {})}


def _walk(name, v, seen, depth=0):
    if v is None or isinstance(v, (str, bytes)) or depth > 8 or name.startswith("__"):
        return
    yield name, v
    if id(v) not in seen:
        seen.add(id(v))
        for k, x in _inside(name, v):
            yield from _walk(k, x, seen, depth + 1)


def _inside(name, v):
    """What else to look at in v: the entries of a list or dict, the attributes of an object or a layer of the user's own class,
    and the modules, optimizers and schedules that an object of some library holds."""
    if isinstance(v, (bool, int, float, np.ndarray, np.generic, type, ModuleType, FunctionType, MethodType)) or _jax_leaves(v) \
            or _plain_numbers(v):
        return []
    if isinstance(v, dict):
        return [(f"{name}.{k}", x) for k, x in v.items()]
    if isinstance(v, (list, tuple, deque)):
        return [(f"{name}.{k}", x) for k, x in v._asdict().items()] if hasattr(v, "_asdict") else \
            [(f"{name}[{i}]", x) for i, x in enumerate(v)]
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(v, torch.nn.Module) and not _is_keras(v):              # layers in a plain list, a counter
        return [(".".join(x for x in (name, path, k) if x), x) for path, m in _inner(v).named_modules() if _users_own(type(m))
                for k, x in vars(m).items() if k[0] != "_" and k != "training"]
    if _looks_like_optimizer(v):                                                 # one around another, such as SAM around SGD
        return [(f"{name}.{k}", x) for k, x in getattr(v, "__dict__", {}).items()
                if _looks_like_optimizer(x) and getattr(x, "state", x) is not getattr(v, "state", None)]
    if _self_contained(v):
        return []
    every = _open(v)
    return [(f"{name}.{k.lstrip('_')}", x) for k, x in _attributes(v).items() if every or _self_contained(x)]


def _plain_numbers(v) -> bool:
    """A list of plain numbers, such as all losses so far. It counts as a single entry."""
    return isinstance(v, (list, tuple)) and len(v) > 0 and all(issubclass(kind, NUMBERS) for kind in set(map(type, v)))


def _open(v) -> bool:
    """An object of a class that was written for this training, such as a wrapper or an average, but not its data."""
    return _users_own(type(v)) and bool(_attributes(v)) and not _self_contained(v) and \
        not any(hasattr(type(v), x) for x in ("__getitem__", "__iter__", "__next__"))


@cache
def _users_own(kind):
    """Whether this class or function isn't part of an installed library."""
    file = getattr(sys.modules.get(kind.__module__), "__file__", None) or ""
    installed = kind.__module__.split(".")[0] in sys.stdlib_module_names or re.search("(site|dist)-packages", file)
    return kind is SimpleNamespace or not installed


def users_objects(model) -> dict:
    """The classes and functions of a Keras model that aren't from Keras, by name. It needs them to load the model again."""
    def flat(x):
        x = list(x.values()) if isinstance(x, dict) else x
        return [z for y in x for z in flat(y)] if isinstance(x, (list, tuple)) else [x]
    found = [model, *model._flatten_layers(), model.optimizer, *flat(model.loss)]
    found += flat(getattr(getattr(model, "_compile_metrics", None), "_user_metrics", None))
    found += [v for x in found if hasattr(x, "__dict__") for v in vars(x).values()]             # an activation, a schedule, ...
    kinds = [x if isinstance(x, (type, FunctionType)) else type(x) for x in found]
    return {x.__name__: x for x in kinds if _users_own(x)}


def _self_contained(v):
    """Modules, optimizers, schedules and loss scalers say themselves what they hold."""
    torch = sys.modules.get("torch")
    return _is_keras(v) or _looks_like_optimizer(v) or _looks_like_scheduler(v) or _looks_like_scaler(v) or torch is not None and \
        isinstance(v, (torch.nn.Module, torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler, torch.Tensor, torch.Generator))


def as_array(x) -> np.ndarray | None:
    """A copy of x as a NumPy array of at least 32 bits, or None if it isn't numeric."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and isinstance(x, torch.Tensor):
            x = x.detach().cpu()
            x = x.to_padded_tensor(0.0) if x.is_nested else x.dequantize() if x.is_quantized else x.to_dense()
            x = x.resolve_conj().resolve_neg()
            x = (x.float() if x.is_floating_point() and x.dtype not in (torch.float32, torch.float64) else x).numpy()
        if _is_low_float(x):
            x = np.asarray(x).astype(np.float32)
        a = _copy(np.asarray(x))
    except Exception:
        return None
    if a.dtype == bool:
        a = a.astype(np.int64)
    if np.iscomplexobj(a):
        a = np.stack([a.real, a.imag], -1)
    return a if np.issubdtype(a.dtype, np.number) else None


def _copy(a):
    """A copy of a. If there is one already, it's the same, so that a large dataset isn't kept again for every step."""
    if a.nbytes < 1e7:
        return np.array(a)
    key = a.shape, a.dtype.str, a.ravel()[::a.size // 1000].tobytes()
    b = LARGE.get(key)
    if b is None or not np.array_equal(a, b):
        b = LARGE[key] = np.array(a)
    return b


def _is_low_float(x) -> bool:
    return str(getattr(x, "dtype", "")) in ("bfloat16", "float16")


def _jax_leaves(value) -> list:
    jax = sys.modules.get("jax")
    if jax is None:
        return []
    try:
        return [x for x in jax.tree_util.tree_leaves(value) if isinstance(x, jax.Array)]
    except Exception:
        return []


def _below(path) -> str:
    """Where a JAX array is inside of an attribute, written as for arrays of NumPy, which it may be after a restart."""
    return re.sub(r"\['([^']*)'\]", r".\1", sys.modules["jax"].tree_util.keystr(path))


def _put(out, name, kind, value, sure=True, dtype=None):
    a = as_array(value)
    if a is not None and a.size:
        while name in out:
            name += "'"
        out[name] = Item(kind, a, str(dtype or getattr(value, "dtype", "")).replace("torch.", ""), sure)


def _read(name, v, out, seen, parts, trained):
    """Puts what v itself holds into `out`. `_walk` has already looked inside of it."""
    torch, jax = sys.modules.get("torch"), sys.modules.get("jax")
    if isinstance(v, NUMBERS) or _plain_numbers(v):
        return _put(out, name, "lr" if name.lower() in ("lr", "learning_rate") else "counter", v)
    v = _inner(v) if torch is not None and isinstance(v, torch.nn.Module) else v
    if id(v) in seen:
        return
    seen.add(id(v))
    attribute = name.split(".")[-1].lower()
    if _is_keras(v):
        _keras(name, v, out)
    elif torch is not None and isinstance(v, torch.nn.Module):
        _module(name, v, out, seen, trained)
    elif torch is not None and isinstance(v, torch.Tensor):
        _put(out, name, "weights" if v.requires_grad and v.is_leaf and (trained is None or id(v) in trained) else "other", v)
        if v.is_leaf and v.grad is not None:
            _put(out, f"{name}.grad", "grads", v.grad)
    elif _looks_like_optimizer(v):
        _optimizer(name, v, out, parts)
    elif _looks_like_scheduler(v):
        _scheduler(name, v, out)
    elif _looks_like_scaler(v):
        for k, x in v.state_dict().items():
            _put(out, f"{name}.{k}", "scaler", x)
    elif generator := _generator(v):
        _put(out, name, "random", zlib.crc32(repr(generator).encode()))
    elif _jax_leaves(v):
        for path, x in jax.tree_util.tree_flatten_with_path(v)[0]:
            if isinstance(x, jax.Array):
                full, x = name + _below(path), jax.random.key_data(x) if "key" in str(x.dtype) else x
                _put(out, full, _guess(full, attribute, jax.numpy.issubdtype(x.dtype, jax.numpy.inexact)), x, False)
    elif isinstance(v, np.memmap) and not v.flags.writeable:                                 # a file with data, perhaps a huge one
        return
    elif isinstance(v, np.ndarray):
        _put(out, name, _guess(name, attribute, np.issubdtype(v.dtype, np.inexact)), v, False)
    elif callable(getattr(v, "state_dict", None)) and not _open(v):          # an average of the weights, a data loader, ...
        try:
            entries = list(_flat("", v.state_dict()))
        except Exception:
            return
        for path, x in entries:
            _put(out, name + path, "other", x)


def _generator(v):
    """The state of a generator of random numbers that a training keeps for itself, or None if v isn't one."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(v, torch.Generator):
        return v.get_state().tolist()
    if isinstance(v, np.random.Generator):
        return v.bit_generator.state
    return v.get_state() if isinstance(v, np.random.RandomState) else v.getstate() if isinstance(v, random.Random) else None


def _guess(name, attribute, decimal) -> str:
    """What an array is for, going by its name: JAX and NumPy don't say."""
    if "batch_stats" in name:                                                             # as Flax calls the averages of batch norm
        return "buffers"
    outer = re.split(r"[.\[]", name.lower())                                              # up to where the names of layers begin
    outer = outer[:next((i for i, x in enumerate(outer) if re.search("param|weight|model", x)), len(outer))]
    if outer and re.search(r"\.(mu|nu|count|trace|acc_grads|inner_state)\b", name):       # as Optax calls them
        return "optimizer"
    if re.search("(^|_)(loss|losses|metrics?)(_|$)", attribute):
        return "other"
    if any(re.search("(^|_)(grads?|gradients?)(_|$)", x) for x in outer):
        return "grads"
    for kind, words in (("lr", "learning_rate"), ("optimizer", r"(?<![a-z])opt(s|im|imizers?)?(?![a-z])"),
                        ("weights", "param|weight|model"), ("optimizer", "state|tx|momentum|velocity")):
        if re.search(words, name.lower()) and (decimal or kind != "weights"):
            return kind
    return "weights" if decimal else "other"


def _module(name, m, out, seen, trained):
    # A copy of the model that no optimizer has, such as the best one so far or a teacher, isn't trained.
    trains = trained is None or any(id(p) in trained for p in m.parameters())

    def new(x):                                        # not yet listed as a part of another module, and with a shape
        again = (id(x), "listed") in seen
        seen.add((id(x), "listed"))
        return not again and not sys.modules["torch"].nn.parameter.is_lazy(x)
    for k, p in m.named_parameters():
        if new(p):
            _put(out, _plain(f"{name}.{k}"), "weights" if p.requires_grad and trains else "average", p)
            if p.grad is not None:
                _put(out, _plain(f"{name}.{k}.grad"), "grads", p.grad)
    for k, b in m.named_buffers():
        if new(b):
            _put(out, _plain(f"{name}.{k}"), "buffers", b)
    _put(out, f"{name}.training", "mode", [x.training for x in m.modules()])


def _inner(module):
    return getattr(module, "_orig_mod", module)        # what torch.compile wraps


def _plain(name):
    return name.replace("._orig_mod", "")              # torch.compile puts this in front of every weight


def _looks_like_optimizer(v):
    return hasattr(v, "param_groups") and hasattr(v, "state_dict") and hasattr(v, "step")


def _looks_like_scheduler(v):
    return hasattr(v, "state_dict") and hasattr(v, "step") and (hasattr(v, "get_last_lr") or hasattr(v, "last_epoch"))


def _looks_like_scaler(v):
    return hasattr(v, "state_dict") and hasattr(v, "get_scale")


def _optimizer(name, opt, out, parts):
    names = {id(p): _plain(f"{a}.{k}") for a, m in parts if hasattr(m, "named_parameters") for k, p in m.named_parameters()}
    try:
        sd = opt.state_dict()
        groups, state = sd["param_groups"], sd["state"]
    except Exception:
        return
    live = [p for g in opt.param_groups for p in g["params"]]
    for gi, g in enumerate(groups):
        tag = f"{name}.group{gi}" if gi else name
        for k, x in g.items():
            if k == "params" or k in SKIP_KEYS or isinstance(x, (str, type(None))):
                continue
            for j, y in enumerate(x if isinstance(x, (tuple, list)) else [x]):
                suffix = f"[{j}]" if isinstance(x, (tuple, list)) else ""
                if as_array(y) is not None:
                    _put(out, f"{tag}.{k}{suffix}", "lr" if k == "lr" else "optimizer", y)
    for i, s in state.items():
        who = names.get(id(live[i]), f"weight {i}") if isinstance(i, int) and i < len(live) else str(i)
        for k, x in (s.items() if isinstance(s, dict) else []):
            for path, y in _flat(k, x):
                _put(out, f"{name}.{path} of {who}", "optimizer", y)


def _flat(path, x):
    if isinstance(x, dict):
        for k, y in x.items():
            yield from _flat(f"{path}.{k}", y)
    elif isinstance(x, (list, tuple)):
        for i, y in enumerate(x):
            yield from _flat(f"{path}[{i}]", y)
    elif x is not None and not isinstance(x, str):
        yield path, x


def _scheduler(name, sched, out):
    try:
        sd = sched.state_dict()
    except Exception:
        sd = {k: v for k, v in vars(sched).items() if not hasattr(v, "param_groups")}
    for k, x in sd.items():
        if k in SKIP_KEYS:
            continue
        for path, y in _flat(k, x):
            if isinstance(y, (int, float)) or as_array(y) is not None and not callable(y):
                _put(out, f"{name}.{path.lstrip('_')}", "schedule", y)


def _keras(name, model, out):
    plain, count = {}, {}            # Keras numbers its layers across all models it ever built, here they count from 0 in each
    for layer in model._flatten_layers(include_self=False):
        kind = re.sub("([a-z])([A-Z])", r"\1_\2", re.sub("(.)([A-Z][a-z]+)", r"\1_\2", type(layer).__name__)).lower()
        if re.fullmatch(rf"{kind}(_\d+)?", layer.name) and layer.name not in plain:
            n = count[kind] = count.get(kind, -1) + 1
            plain[layer.name] = f"{kind}_{n}" if n else kind
    numbered = re.compile(rf"(?<![A-Za-z0-9])({'|'.join(sorted(map(re.escape, plain), key=len, reverse=True))})(?![A-Za-z0-9]|_\d)")

    def path(v):
        full = re.sub(rf"(^|/){re.escape(model.name)}[/_]", r"\1", getattr(v, "path", v.name))
        return numbered.sub(lambda m: plain[m[1]], full) if plain else full
    trainable = {id(v) for v in model.trainable_variables}
    for v in model.variables:
        if "seed_generator_state" not in path(v):
            _put(out, f"{name}.{path(v)}", "weights" if id(v) in trainable else "buffers", _keras_value(v), dtype=v.dtype)
    opt = getattr(model, "optimizer", None)
    if opt is not None:
        for v in opt.variables:
            where = path(v).split("/", 1)[-1]                         # without the optimizer's own name, which is numbered too
            kind = "lr" if "learning_rate" in where else "scaler" if "scale" in where else \
                "average" if where.endswith("_average") else "optimizer"
            _put(out, f"{name}.optimizer.{where}", kind, _keras_value(v), dtype=getattr(v, "dtype", None))
        try:
            _put(out, f"{name}.optimizer.lr", "lr", float(opt.learning_rate))
        except Exception:
            pass


def _keras_value(v):
    keras = sys.modules["keras"]
    x = v.value if hasattr(v, "value") and not callable(v.value) else v
    if "float16" in str(getattr(x, "dtype", "")):
        x = keras.ops.cast(x, "float32")
    return keras.ops.convert_to_numpy(x)
