"""Healthy trainings in other libraries: no false alarm. Each test is skipped where its library isn't installed."""
import copy
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

import twinrun

os.environ.setdefault("KERAS_BACKEND", "jax")
draw = np.random.default_rng(0)
ARRAYS = [(draw.normal(size=(4, 6)).astype("float32"), draw.normal(size=(4, 1)).astype("float32")) for _ in range(12)]


def test_transformers():
    pytest.importorskip("transformers")
    from twinrun.bugs import transformers_accumulation as bug

    def make(**change):
        trainer = bug.make(**change)
        trainer.eval_dataset = bug.data[:4]
        trainer.model.config.attention_dropout = 0.1
        for layer in trainer.model.model.layers:
            layer.self_attn.attention_dropout = 0.1
        return trainer
    report = twinrun.check(make)
    assert report.ok, report
    assert {r.check for r in report.results if r.status == "ok"} >= {"same twice", "weights move", "restart", "evaluating",
                                                                     "accumulation"}
    assert "the log hides it" in report["broken batch"].text


def test_transformers_that_evaluates_and_saves():
    pytest.importorskip("transformers")
    from twinrun.bugs import transformers_best_model as bug
    skip = ["restart", "accumulation", "broken batch"]
    report = twinrun.check(lambda **change: bug.make(**({"save_steps": 100} | change)), skip=skip)
    assert report.ok and "best model" not in [r.check for r in report.results], report

    def make(**change):                                                        # this schedule can't do without a metric
        plateau = {"lr_scheduler_type": "reduce_lr_on_plateau", "lr_scheduler_kwargs": {"patience": 0, "threshold": 0.5}}
        return bug.make(**(plateau | {"load_best_model_at_end": False, "eval_steps": 2} | change))
    report = twinrun.check(make, skip=["accumulation", "broken batch"], different=[{"lr_scheduler_type": "constant"}])
    assert report.ok and report["restart"].status == report["different"].status == "ok", report


def test_transformers_that_stops_too_early():
    pytest.importorskip("transformers")
    from twinrun.bugs import transformers_accumulation as bug
    report = twinrun.check(lambda **change: bug.make(**(change or {"max_steps": 3})), skip=["restart", "broken batch"])
    assert report["accumulation"].status == "FAIL" and "ends after 3 updates" in report["accumulation"].text, report


def test_transformers_with_shared_arguments_and_early_stopping():
    transformers = pytest.importorskip("transformers")
    from twinrun.bugs import transformers_best_model as bug
    args = bug.make(eval_steps=2, save_steps=2, num_train_epochs=2).args
    before = dict(vars(args))

    def make():
        trainer = bug.make()
        trainer.args = args
        trainer.add_callback(transformers.EarlyStoppingCallback(early_stopping_patience=1))
        return trainer
    report = twinrun.check(make, skip=["broken batch"])
    assert report.ok and report["restart"].status == "ok", report
    assert vars(args) == before                                                 # the user goes on to train with them


def test_transformers_that_uses_lists_of_rows_twice():                             # as TRL does for GRPO
    pytest.importorskip("transformers")
    from twinrun.bugs import transformers_accumulation as bug

    def make(**change):
        trainer = bug.make(**change)
        join, trainer.data_collator = trainer.data_collator, list
        trainer.compute_loss = lambda model, rows, **kw: model(**join(rows)).loss
        trainer._get_train_sampler = lambda *a: [i for b in range(0, 24, 2) for i in (b, b + 1, b, b + 1)]
        return trainer
    report = twinrun.check(make, skip=["restart", "accumulation"])
    assert report["data order"].status == "ok" and "on purpose" in report["data order"].text, report
    assert "the log hides it" in report["broken batch"].text, report


def test_transformers_with_a_second_network():                                    # as TRL does for DPO with sync_ref_model
    transformers = pytest.importorskip("transformers")
    from twinrun.bugs import transformers_accumulation as bug

    class Follow(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, model, **kw):
            for old, new in zip(self.reference.parameters(), model.parameters()):
                old.data.lerp_(new.data, 0.5)

    def make(**change):
        trainer, follow = bug.make(**change), Follow()
        trainer.reference = follow.reference = copy.deepcopy(trainer.model)
        trainer.add_callback(follow)
        return trainer
    report = twinrun.check(make, skip=["accumulation", "broken batch"])
    assert report["weights move"].status == "ok" and report["restart"].status == "FAIL", report
    assert "averaged or frozen weights (reference.model" in report["restart"].text, report


def test_transformers_with_random_masks():
    pytest.importorskip("transformers")
    import torch

    from twinrun.bugs import transformers_accumulation as bug

    def masked(rows):
        ids = torch.stack([row["input_ids"] for row in rows])
        return {"input_ids": torch.where(torch.rand(ids.shape) < 0.3, 1, ids), "labels": ids}

    def make(**change):
        trainer = bug.make(**change)
        trainer.data_collator = masked
        return trainer
    report = twinrun.check(make, skip=["broken batch"])
    assert report.ok and report["restart"].status == "note" and "random changes" in report["restart"].text, report


def test_transformers_that_evaluates_later_and_changes_the_weights():
    pytest.importorskip("transformers")
    from twinrun.bugs import transformers_best_model as bug

    def make(**change):
        trainer = bug.make(**({"eval_delay": 100, "load_best_model_at_end": False} | change))
        evaluate = trainer.evaluate

        def careless(*args, **kwargs):
            for p in trainer.model.parameters():
                p.data *= 0.9
            return evaluate(*args, **kwargs)
        trainer.evaluate = careless
        return trainer
    result = twinrun.check(make, skip=["restart", "accumulation", "broken batch"])["evaluating"]
    assert result.status == "FAIL" and "weights" in result.text, result


def test_transformers_with_settings_that_never_arrive():
    pytest.importorskip("transformers")
    from twinrun.bugs import transformers_accumulation as bug
    result = twinrun.check(lambda **change: bug.make(), skip=["restart", "broken batch"])["accumulation"]
    assert result.status == "skip" and "gradient_accumulation_steps" in result.text, result


def test_transformers_with_an_average_in_a_callback():
    transformers = pytest.importorskip("transformers")
    from twinrun.bugs import transformers_accumulation as bug

    class Average(transformers.TrainerCallback):
        def on_train_begin(self, args, state, control, model, **kw):
            self.ema = copy.deepcopy(model)

        def on_step_end(self, args, state, control, model, **kw):
            for old, new in zip(self.ema.parameters(), model.parameters()):
                old.data.lerp_(new.data, 0.1)

    def make(**change):
        trainer = bug.make(**change)
        trainer.add_callback(Average())
        return trainer
    result = twinrun.check(make, skip=["accumulation", "broken batch"])["restart"]
    assert result.status == "FAIL" and "averaged or frozen weights (Average.ema" in result.text, result


@pytest.mark.parametrize("shuffle", [False, True])
def test_lightning(shuffle, tmp_path, monkeypatch, capfd):
    lightning = pytest.importorskip("lightning")
    import torch
    monkeypatch.chdir(tmp_path)
    (tmp_path / "last.ckpt").write_text("a checkpoint of the real training")

    class Model(lightning.LightningModule):
        saved = True

        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(6, 1)
            self.register_buffer("average", torch.zeros(6), persistent=self.saved)

        def training_step(self, batch, i):
            self.average.lerp_(batch[0].mean(0), 0.1)
            (tmp_path / self.logger.log_dir).mkdir(exist_ok=True)
            self.logger.experiment.add_scalar("batch", i)
            return ((self.layer(batch[0]) - batch[1]) ** 2).mean()

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=0.01)

    class Forgets(Model):
        saved = False
    saving = lightning.pytorch.callbacks.ModelCheckpoint(tmp_path, save_last=True)

    def make(model=Model, **settings):
        trainer = lightning.Trainer(max_epochs=2, accelerator="cpu", callbacks=[saving], **settings)
        data = torch.utils.data.TensorDataset(*(torch.from_numpy(np.concatenate(a)) for a in zip(*ARRAYS)))
        return trainer, model(), torch.utils.data.DataLoader(data, batch_size=8, shuffle=shuffle)
    report = twinrun.check(make, same=[{"limit_train_batches": "nonsense"}])
    assert [r.check for r in report.failed] == ["same"] and "stops with an error" in report["same"].text, report
    assert not torch.nn.modules.module._global_forward_hooks                    # twinrun's own, for the first step
    result = report["restart"]                                                  # compared at the end of the first epoch
    assert result.status == "note" and "Inside an epoch, a restart begins a whole new pass" in result.text, report
    result = twinrun.check(lambda: make(Forgets))["restart"]
    assert result.status == "FAIL" and "Not restored: model buffers (module.average)" in result.text, result
    assert [p.name for p in tmp_path.iterdir()] == ["last.ckpt"] and "real training" in (tmp_path / "last.ckpt").read_text()
    assert str(saving.dirpath) == str(tmp_path)                                 # the user may train with it next
    assert not capfd.readouterr().out                                           # no progress bars


@pytest.mark.parametrize("forgets", [False, True])
def test_lightning_with_hooks_and_callbacks(forgets):
    lightning = pytest.importorskip("lightning")
    import torch
    pl = lightning.pytorch
    data = torch.utils.data.TensorDataset(*(torch.from_numpy(np.concatenate(a)) for a in zip(*ARRAYS)))

    class Model(lightning.LightningModule):
        """Steps its schedule in a hook of its own, as Lightning's guide does with manual optimization."""
        def __init__(self):
            super().__init__()
            self.layer, self.automatic_optimization = torch.nn.Linear(6, 1), False

        def loss(self, batch):
            return ((self.layer(batch[0]) - batch[1]) ** 2).mean()

        def training_step(self, batch, i):
            self.optimizers().zero_grad()
            self.manual_backward(self.loss(batch))
            self.optimizers().step()

        def validation_step(self, batch, i):
            self.log("val_loss", self.loss(batch))

        def on_train_epoch_end(self):
            self.lr_schedulers().step()

        def configure_optimizers(self):
            optimizer = torch.optim.AdamW(self.parameters(), lr=0.02)
            return [optimizer], [torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.3)]

    class Average(pl.Callback):
        def on_train_start(self, trainer, module):
            self.ema = copy.deepcopy(module.layer)

        def on_train_batch_end(self, trainer, module, *_):
            for old, new in zip(self.ema.parameters(), module.layer.parameters()):
                old.data.lerp_(new.data, 0.1)
    stopping = pl.callbacks.EarlyStopping("val_loss", patience=1)               # one for all runs, made at the top of the script

    def make():
        trainer = lightning.Trainer(max_epochs=3, accelerator="cpu", logger=False, enable_checkpointing=False,
                                    callbacks=[stopping] + [Average()] * forgets)
        return trainer, Model(), *(torch.utils.data.DataLoader(data, batch_size=12) for _ in range(2))
    report = twinrun.check(make, skip="broken batch")
    if forgets:
        assert "averaged or frozen weights (Average.ema" in report["restart"].text and not report.ok, report
    else:
        assert report.ok and "Resuming from a checkpoint gives the same model" in report["restart"].text, report
    assert stopping.wait_count == 0 and stopping.best_score == np.inf           # as if it had never been used


def test_keras():
    keras = pytest.importorskip("keras")

    def absolute(y, out):                                                       # a loss that load_model() doesn't know
        return keras.ops.mean(keras.ops.abs(y - out))

    def make():
        model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8, activation="tanh"), keras.layers.Dropout(0.2),
                                  keras.layers.Dense(1)])
        model.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(0.01, 12)), loss=absolute)
        return model

    def goes_on(checks):
        keras.backend.clear_session()
        keras.utils.set_random_seed(1)
        keras.random.normal((2,)), keras.layers.Dense(1)
        report = twinrun.check(make, ARRAYS) if checks else None
        return report, (keras.ops.convert_to_numpy(keras.random.normal((2,))).tolist(), keras.layers.Dense(1).name)
    report, after = goes_on(True)
    assert report.ok and report["restart"].status == "ok", report
    assert after == goes_on(False)[1]                                           # as if nobody had checked anything in between

    def accumulating(accumulate=3):
        model = keras.Sequential([keras.Input((6,)), keras.layers.Dense(8), keras.layers.Dropout(0.2), keras.layers.Dense(1)])
        steps = None if accumulate == 1 else accumulate                       # Keras doesn't take 1
        model.compile(optimizer=keras.optimizers.SGD(0.01, gradient_accumulation_steps=steps), loss="mse")
        return model
    report = twinrun.check(accumulating, ARRAYS, accumulate=3)
    assert report.ok and report["accumulation"].status == report["batch order"].status == "ok", report

    def builds_itself():                                                       # its weights only exist after the first batch
        model = keras.Sequential([keras.layers.Dense(8, activation="tanh"), keras.layers.Dense(1)])
        model.compile(optimizer="adam", loss="mse")
        return model
    report = twinrun.check(builds_itself, ARRAYS)
    assert report.ok and report["restart"].status == "ok", report


def test_keras_on_pytorch():
    pytest.importorskip("keras")
    pytest.importorskip("torch")
    test = subprocess.run([sys.executable, "-m", "pytest", "-q", __file__, "-k", "test_keras and not pytorch"],
                          env={**os.environ, "KERAS_BACKEND": "torch"}, capture_output=True, text=True)
    assert test.returncode == 0, test.stdout[-3000:]


def test_optax():
    jax = pytest.importorskip("jax")
    optax = pytest.importorskip("optax")
    jnp = jax.numpy

    def updater(accumulate):
        optimizer = optax.MultiSteps(optax.adamw(0.01), accumulate, should_skip_update_fn=optax.skip_not_finite)

        @jax.jit
        def update(params, state, x, y):
            grads = jax.grad(lambda p: jnp.mean((jnp.tanh(x @ p["a"]) @ p["b"] - y) ** 2))(params)
            updates, state = optimizer.update(grads, state, params)
            return optax.apply_updates(params, updates), state
        return optimizer.init, update
    updaters = {k: updater(k) for k in (1, 3)}

    class Training:
        def __init__(self, accumulate=3):
            key = jax.random.key(0)
            self.params = {"a": jax.random.normal(key, (6, 8)), "b": jax.random.normal(key, (8, 1))}
            init, self.update = updaters[accumulate]
            self.opt_state = init(self.params)

        def step(self, batch):
            self.params, self.opt_state = self.update(self.params, self.opt_state, *batch)

        def save(self, path):
            with open(path, "wb") as f:
                pickle.dump(jax.device_get((self.params, self.opt_state)), f)

        def load(self, path):
            with open(path, "rb") as f:
                self.params, self.opt_state = jax.tree.map(jnp.asarray, pickle.load(f))
    report = twinrun.check(Training, ARRAYS, accumulate=3)
    assert report.ok, report
    assert all(report[c].status == "ok" for c in ("restart", "batch order", "accumulation"))


@pytest.mark.parametrize("complete", [True, False])
def test_jax_with_dropout(complete):
    jax = pytest.importorskip("jax")
    optax = pytest.importorskip("optax")
    jnp = jax.numpy
    optimizer = optax.adam(0.01)

    @jax.jit
    def update(params, opt_state, key, x, y):
        def loss(p):
            h = jnp.tanh(x @ p["optical_flow"])                                # not an optimizer, in spite of its name
            return jnp.mean(((h * jax.random.bernoulli(key, 0.9, h.shape) / 0.9) @ p["adopted_head"] - y) ** 2)
        value, grads = jax.value_and_grad(loss)(params)
        updates, opt_state = optimizer.update(grads, opt_state)
        return optax.apply_updates(params, updates), opt_state, value

    class Training:
        def __init__(self):
            self.key = jax.random.PRNGKey(0)
            self.params = {"optical_flow": jax.random.normal(self.key, (6, 8)), "adopted_head": jnp.ones((8, 1))}
            self.opt_state = optimizer.init(self.params)

        def step(self, batch):
            self.key, key = jax.random.split(self.key)
            self.params, self.opt_state, self.loss = update(self.params, self.opt_state, key, *batch)
            return self.loss

        def save(self, path):
            with open(path, "wb") as f:
                pickle.dump(jax.device_get((self.params, self.key, self.opt_state if complete else None)), f)

        def load(self, path):
            with open(path, "rb") as f:
                self.params, self.key, saved = jax.tree.map(jnp.asarray, pickle.load(f))
            self.opt_state = saved if complete else self.opt_state
    report = twinrun.check(Training, ARRAYS)
    assert report["weights move"].status == "ok" and report["restart"].status == ("ok" if complete else "FAIL"), report
    if not complete:
        assert "Not restored: optimizer state (opt_state" in report["restart"].text, report


@pytest.mark.parametrize("mistake", [None, "never set to zero", "clipped every time"])
def test_jax_that_adds_up_gradients_itself(mistake):
    jax = pytest.importorskip("jax")
    optax = pytest.importorskip("optax")
    jnp = jax.numpy
    optimizer = optax.adam(0.01)

    @jax.jit
    def grad(params, x, y):
        def loss(p):
            out = jnp.tanh(x @ p["a"]) @ p["b"]
            return jnp.mean((out - y) ** 2), out
        return jax.value_and_grad(loss, has_aux=True)(params)

    class Training:
        def __init__(self, accumulate=3):
            key, self.k = jax.random.key(0), accumulate
            self.params = {"a": jax.random.normal(key, (6, 8)), "b": jax.random.normal(key, (8, 1))}
            self.opt_state = optimizer.init(self.params)
            self.clear()

        def clear(self):
            self.grads = jax.tree.map(jnp.zeros_like, self.params)

        def step(self, batch, i):
            (loss, self.output), new = grad(self.params, *batch)                # and keeps its last output
            self.grads = jax.tree.map(lambda a, b: a + b / self.k, self.grads, new)
            if mistake == "clipped every time":
                self.grads = jax.tree.map(lambda g: g * min(1, 0.1 / float(optax.global_norm(self.grads))), self.grads)
            if (i + 1) % self.k == 0:
                updates, self.opt_state = optimizer.update(self.grads, self.opt_state)
                self.params = optax.apply_updates(self.params, updates)
                if mistake != "never set to zero":
                    self.clear()
            return loss
    report = twinrun.check(Training, ARRAYS, accumulate=3)
    if mistake is None:
        assert report.ok and report["old gradients"].status == report["accumulation"].status == "ok", report
    elif mistake == "never set to zero":
        assert "Is grads.a and grads.b set back to zero" in report["old gradients"].text, report
    else:
        assert report["batch order"].status == report["accumulation"].status == "FAIL", report


def test_flax_names():
    """The running averages of batch norm are no weights, wherever they are kept."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    @jax.jit
    def update(params, stats, x, y):
        def loss(w):
            mean = x.mean(0)
            return jnp.mean(((x - mean) @ w - y) ** 2), 0.9 * stats + 0.1 * mean
        (value, stats), grads = jax.value_and_grad(loss, has_aux=True)(params["w"])
        return {"w": params["w"] - 0.05 * grads}, stats, value

    class Training:
        def __init__(self):
            self.variables = {"params": {"w": jnp.ones((6, 1))}, "batch_stats": {"mean": jnp.zeros(6)}}

        def step(self, batch):
            params, mean, loss = update(self.variables["params"], self.variables["batch_stats"]["mean"], *batch)
            self.variables = {"params": params, "batch_stats": {"mean": mean}}
            return loss

        def save(self, path):
            np.save(path, np.asarray(self.variables["params"]["w"]))

        def load(self, path):
            self.variables["params"]["w"] = jnp.asarray(np.load(path + ".npy"))
    result = twinrun.check(Training, ARRAYS)["restart"]
    assert result.status == "FAIL" and "model buffers (variables.batch_stats.mean)" in result.text, result


def test_known_bugs_run():
    from twinrun.__main__ import BUGS, library_of, run, version
    names = [p.stem for p in sorted(BUGS.glob("[a-z]*.py")) if version(library_of(p.stem))]
    results = {name: run(name) for name in names[:: max(1, len(names) // 4)]}
    assert results and "can't run" not in results.values(), results
