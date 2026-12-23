"""Trainers that own their loop: transformers.Trainer and Lightning. They run as they are, with their own data and their
own checkpoints; twinrun only watches, and breaks a batch or restarts from a checkpoint when a check asks for it."""
from __future__ import annotations

import copy
import inspect
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from .data import fed_with
from .runs import Plan, Skip, Trace, ask, broken, new_process, no_dropout, prepare, seed_everything, used_up, watch_precision
from .state import Item, snapshot


def find(make, made):
    """The right adapter for what make() returns."""
    transformers = sys.modules.get("transformers")
    if transformers is not None and isinstance(made, transformers.Trainer):
        return HuggingFace(make, made)
    if isinstance(made, (tuple, list)) and len(made) > 1 and hasattr(made[0], "fit") and hasattr(made[1], "training_step"):
        return Lightning(make, made)
    raise TypeError(f"make() returned {type(made).__name__}. Pass some batches as well, or give it a next_batch() method, or "
                    "return a transformers.Trainer or a Lightning (trainer, module, dataloader)")


def _own(callback):
    """A copy for one run: callbacks count and remember things, and the user may give the same ones to every trainer."""
    new = copy.copy(callback)
    for k, v in vars(new).items() if hasattr(new, "__dict__") else ():
        if isinstance(v, (dict, list, set)):
            setattr(new, k, copy.copy(v))
    return new


class _Trainer:
    own_data, replays, inside, starts_over, ends = True, False, "", "", ()                                       # see runs.Loop
    saving, log_hides_nan, workers, indexed = frozenset(), False, None, False

    def __init__(self, make, made):
        self.make = make
        self.folders = tempfile.TemporaryDirectory(prefix="twinrun-")

    def can_restart(self):
        pass

    def can_evaluate(self):
        raise Skip()

    def best_model(self):
        raise Skip()

    def made(self, plan):
        if plan.order is not None:
            raise Skip()
        new_process(7919 if plan.load else 0)
        return self.make(**plan.change)

    def run(self, plan=Plan()):
        trace = Trace(plan.first)
        try:
            made = self.made(plan)
        except Exception as e:
            if not plan.change:
                raise
            trace.failed(e)                                       # it doesn't take this setting
            return trace
        return self.train(made, plan, trace)

    def begin_batch(self, batch, plan):
        """The same batch meets the same random numbers in every run. Returns what the state after this step says about it."""
        fed = fed_with(batch, plan)
        seed_everything(int(fed["data"].value[0]) % 2**31 + 1000 * plan.noise)
        return fed


class HuggingFace(_Trainer):
    """A transformers.Trainer. One step here is one update of the weights. Checkpoints are written after each of them, and
    nothing is evaluated, except where a check is about these settings or the schedule needs a metric."""

    saving = frozenset({"eval_strategy", "eval_steps", "save_strategy", "save_steps", "save_total_limit", "load_best_model_at_end",
                        "metric_for_best_model", "greater_is_better"})

    def __init__(self, make, made):
        super().__init__(make, made)
        self.args, self.data = made.args, made.train_dataset
        self.window, self.accumulate = 1, made.args.gradient_accumulation_steps
        self.batch_size, self.log_hides_nan = made.args.per_device_train_batch_size, made.args.logging_nan_inf_filter
        self.workers = made.args.dataloader_num_workers
        self.by_metric = made.args.lr_scheduler_type in ("reduce_lr_on_plateau", "greedy")
        self.evaluates = made.eval_dataset is not None and not self.by_metric
        self.cannot = ("loss goes down", "batch order", "running longer") + ("evaluating",) * (not self.evaluates)

    def example(self):
        return SimpleNamespace(model=self.made(Plan()).model)

    def can_evaluate(self):
        if not self.evaluates:
            raise Skip()

    def repeated(self):
        n = len(self.data)
        return self.data.select([0] * n) if hasattr(self.data, "select") else [self.data[0]] * n

    def train(self, trainer, plan, trace):
        from torch.nn import Module
        from transformers import EarlyStoppingCallback, TrainerCallback
        from transformers.utils import logging
        if plan.clear:                                            # it clears the gradients itself
            raise Skip()
        seen = []
        args = trainer.args = copy.copy(trainer.args)             # the user may go on to train with the same ones
        if plan.batches is not None:
            trainer.train_dataset = plan.batches
        args.output_dir, args.push_to_hub = plan.save or tempfile.mkdtemp(dir=self.folders.name), False
        if not plan.own:
            args.save_strategy, args.save_steps = "steps" if plan.save else "no", 1
            args.save_total_limit, args.load_best_model_at_end, args.eval_delay = None, False, 0
            if not self.by_metric:
                args.eval_strategy, args.eval_steps = "steps" if plan.evaluate else "no", 1
        trainer.callback_handler.callbacks = [_own(cb) for cb in trainer.callback_handler.callbacks]
        for cb in list(trainer.callback_handler.callbacks):       # no progress bars, and nothing sent to a dashboard
            if "integrations" in type(cb).__module__ or type(cb).__name__ in ("ProgressCallback", "PrinterCallback") or \
                    isinstance(cb, EarlyStoppingCallback) and not plan.own:
                trainer.remove_callback(cb)
        callbacks = list(trainer.callback_handler.callbacks)

        def look():
            model = trainer.accelerator.unwrap_model(trainer.model)
            others = {k: m for k, m in vars(trainer).items() if isinstance(m, Module) and m is not model and k != "model_wrapped"}
            others |= {type(cb).__name__: cb for cb in callbacks}                  # one may keep an average of the weights
            state = snapshot(SimpleNamespace(**others, model=model, opt=trainer.optimizer, scheduler=trainer.lr_scheduler,
                                             scaler=trainer.accelerator.scaler))
            if seen:
                state |= {k: Item("data", np.concatenate([fed[k].value for fed in seen])) for k in seen[0]}
                seen.clear()
            return state

        class Watch(TrainerCallback):
            def on_train_begin(self, args, state, control, **kw):
                prepare(SimpleNamespace(model=trainer.accelerator.unwrap_model(trainer.model)), plan, trace)
                trace.start = look()

            def on_step_end(self, args, state, control, **kw):
                trace.gradients.append(dict(trace.collected))
                trace.after.append(look())
                if trace.last == plan.stop:
                    control.should_training_stop = True

        inner = trainer.training_step

        def training_step(model, inputs, *a, **kw):
            seen.append(self.begin_batch(inputs, plan))
            with watch_precision(trace):
                if plan.bad == plan.first + len(trace.after) and len(seen) == 1:
                    inputs, scope = broken(SimpleNamespace(model=model), inputs, plan)
                    with scope:
                        return inner(model, inputs, *a, **kw)
                return inner(model, inputs, *a, **kw)
        trainer.training_step = training_step
        trainer.add_callback(Watch())
        logging.disable_progress_bar()
        try:
            with no_dropout(plan):
                trainer.train(resume_from_checkpoint=f"{plan.load[0]}/checkpoint-{plan.load[1]}" if plan.load else None)
            if plan.own and trace.after:                          # load_best_model_at_end changes the weights once more
                trace.after[-1].update(snapshot(SimpleNamespace(model=trainer.accelerator.unwrap_model(trainer.model))))
            if plan.evaluate:
                trace.scores = ask(trainer.evaluate, SimpleNamespace(model=trainer.model), trace)
        except Skip:
            raise
        except Exception as e:
            trace.failed(e)
        return trace

    def accumulated_and_whole(self, batches=None, **plan):
        change = {"gradient_accumulation_steps": 1, "per_device_train_batch_size": self.batch_size * self.accumulate}
        takes = inspect.signature(self.make).parameters
        if not (any(p.kind == p.VAR_KEYWORD for p in takes.values()) or set(change) <= set(takes)):
            raise Skip("let make(**change) pass its keywords on to TrainingArguments to compare with one big batch")
        args = self.made(Plan(change=change)).args
        if ignored := [k for k, v in change.items() if getattr(args, k) != v]:
            raise Skip(f"make() takes {ignored[0]}, but doesn't pass it on to TrainingArguments, so I can't compare with one big "
                       "batch")
        a, b = (self.run(Plan(batches=batches, change=c, gradients=True, **plan)) for c in ({}, change))
        return a, b, [(j, j) for j in range(1, min(a.last, b.last) + 1)]

    def best_model(self):
        """Pretends that the first evaluation was the best one, and saves as rarely as this training does. Returns how rarely,
        and from which step the final model comes, and the last step."""
        args = self.args
        if not (args.load_best_model_at_end and args.eval_strategy == args.save_strategy == "steps"):
            raise Skip()
        every = round(args.save_steps / args.eval_steps)
        if every < 2:
            raise Skip()
        make, name = self.make, "eval_" + args.metric_for_best_model.removeprefix("eval_")

        def with_fake_metric(**change):
            trainer = make(**change)
            trainer.args = copy.copy(trainer.args)
            trainer.args.eval_steps, trainer.args.save_steps = 1, min(every, 4)
            evaluate = trainer.evaluate
            trainer.evaluate = lambda *a, **kw: {**evaluate(*a, **kw), name: trainer.state.global_step * (
                -1.0 if args.greater_is_better else 1.0)}
            return trainer
        self.make = with_fake_metric
        try:
            t = self.run(Plan(own=True))
        finally:
            self.make = make
        if t.error or t.last < 5:
            raise Skip(t.error or "give it more steps")
        weights = {q: v.value for q, v in t.after[-1].items() if v.kind == "weights"}
        same = [s for s in range(1, t.last) if all(np.array_equal(t.at(s)[q].value, v) for q, v in weights.items())]
        return every, (same or [t.last])[0], t.last


class Lightning(_Trainer):
    """A Lightning (trainer, module, dataloader or datamodule). One step here is one batch. Checkpoints are written after
    every batch and, instead of the last one, at the end of an epoch, where Lightning's own come from."""

    cannot = ("loss goes down", "evaluating", "batch order", "accumulation", "running longer")
    inside = "Lightning only writes checkpoints there if you ask for one by time (train_time_interval) or by hand."
    starts_over = "Inside an epoch, a restart begins a whole new pass over the data, so some of it is used twice and some " \
                  "never. Lightning does that with every checkpoint written there, for example with every_n_train_steps, " \
                  "unless the data loader keeps its own place, as StatefulDataLoader from torchdata does."

    def __init__(self, make, made):
        super().__init__(make, made)
        self.window = self.accumulate = made[0].accumulate_grad_batches
        self.ends = set()

    def train(self, made, plan, trace):
        pl = sys.modules.get("lightning.pytorch") or sys.modules["pytorch_lightning"]
        trainer, module, *data = made
        subject, scopes = self, []

        def look(fed=None):
            scaler = getattr(trainer.precision_plugin, "scaler", None)
            state = snapshot(SimpleNamespace(module=module, scaler=scaler, **{f"opt{i or ''}": o for i, o in
                             enumerate(trainer.optimizers)}, **{f"scheduler{i or ''}": c.scheduler for i, c in
                             enumerate(trainer.lr_scheduler_configs)}, **{type(cb).__name__: cb for cb in callbacks}))
            return state | (fed or {})

        class Watch(pl.callbacks.Checkpoint):                      # these come last, after the hooks of the module itself
            def on_train_epoch_start(self, trainer, module):
                seed_everything(trainer.current_epoch)             # an epoch has the same random order in every run
                data = getattr(trainer.fit_loop, "_data_fetcher", None)
                if not trace.after and getattr(data, "length", None):         # Lightning began the first one before this
                    iter(data)

            def on_train_start(self, trainer, module):
                prepare(SimpleNamespace(model=module), plan, trace)
                trace.start = look()

            def on_train_batch_start(self, trainer, module, batch, batch_idx):
                self.fed = subject.begin_batch(batch, plan)
                scopes.extend([watch_precision(trace), used_up(SimpleNamespace(model=module), plan)])
                if plan.bad == plan.first + len(trace.after):
                    scopes.append(broken(SimpleNamespace(model=module), None, plan)[1])
                for scope in scopes:
                    scope.__enter__()

            def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
                while scopes:
                    scopes.pop().__exit__(None, None, None)
                trace.after.append(look(self.fed))
                if plan.save:
                    trainer.save_checkpoint(f"{plan.save}/step-{trace.last}.ckpt")
                if trace.last == plan.stop:
                    trainer.should_stop = True

            def on_train_epoch_end(self, trainer, module):
                subject.ends.add(trace.last)
                if trace.after:
                    trace.after[-1] = look(self.fed)
                if plan.save:
                    trainer.save_checkpoint(f"{plan.save}/step-{trace.last}.ckpt")

        class NoLogger(pl.loggers.logger.DummyLogger):
            save_dir = root_dir = log_dir = os.path.join(self.folders.name, "logs")
        trainer.loggers = [NoLogger() for _ in trainer.loggers]   # nothing is sent to a dashboard or left in the user's folders
        trainer._default_root_dir = NoLogger.save_dir
        callbacks = [_own(cb) for cb in trainer.callbacks if not
                     isinstance(cb, (pl.callbacks.ProgressBar, pl.callbacks.ModelSummary))]
        trainer.callbacks = [*callbacks, Watch()]
        for cb in trainer.checkpoint_callbacks:
            cb.dirpath = None
        try:
            os.makedirs(plan.save or self.folders.name, exist_ok=True)
            with no_dropout(plan):
                trainer.fit(module, *data, ckpt_path=f"{plan.load[0]}/step-{plan.load[1]}.ckpt" if plan.load else None)
            if trace.after:                                        # some callbacks change the weights at the very end
                trace.after[-1].update(snapshot(SimpleNamespace(module=module)))
        except Skip:
            raise
        except Exception as e:
            trace.failed(e)
        finally:
            while scopes:                                          # it stopped in the middle of a batch
                scopes.pop().__exit__(None, None, None)
        return trace

    def example(self):
        return SimpleNamespace(model=self.made(Plan())[1])

    def accumulated_and_whole(self, batches=None, **plan):
        raise Skip()
