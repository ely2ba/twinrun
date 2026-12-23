# twinrun

**Finds silent bugs in your model training.**

A silent bug doesn't crash anything. The loss still goes down, but the model ends up worse than it should be, and nothing
tells you why. Three real examples:

- You **resume from a checkpoint**, and 98% of the weights are not restored. *(Transformers, with ViT)*
- You turn on **gradient accumulation** over 4 batches, and the gradients come out 4 times too big. *(Transformers, with BERT classifiers)*
- **One batch has NaN gradients**, and the model never learns anything again. *(the Lion optimizer in timm)*

twinrun catches bugs like these, in the libraries you use and in your own code. It works with PyTorch, Transformers, TRL,
Accelerate, Lightning, Keras and JAX. You don't need a GPU.

## How it works

twinrun runs your training code twice with a tiny model, in two ways that should give the same result. Then it compares the two
models. For example:

```
Run 1:   train 12 steps                                   ->  model A
Run 2:   train 6 steps, save, restart, train 6 more       ->  model B
```

If A and B are different, something got lost in the restart, and twinrun tells you what.

## Install

```bash
pip install git+https://github.com/ely2ba/twinrun
```

## Check your libraries

```bash
twinrun
```

This checks your installed libraries for 50 known bugs and takes a few minutes. 46 of the 50 are still in the latest releases
(December 23, 2026). Some examples:

| Library | Bug |
|---|---|
| Transformers | `load_best_model_at_end=True` often doesn't give you the best model. This happens when you evaluate more often than you save. |
| Keras | The first `evaluate()` returns a wrong score when a `PyDataset` uses several workers. |
| Lightning | In manual optimization with `16-mixed`, `clip_gradients()` clips far too hard, at the start 65,536 times. |
| PyTorch | `AveragedModel` in bfloat16: with an EMA decay of 0.999, most of the averaged weights never change. |
| Accelerate | If you copy the last loop of the official guide on gradient synchronization, only the last batch before each optimizer step counts. The others are thrown away. |
| SpeechBrain | With dynamic batching on one GPU, every epoch gets the same batches in the same order. |

**[See all 50 bugs](BUGS.md)**

## Check your own training

Put your training code into a small class. Here is one with a bug in it:

```python
import torch
import twinrun

class Training:
    def __init__(self):
        self.model = torch.nn.Linear(6, 1)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=12)

    def step(self, batch):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self.model(x), y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        return loss

    def save(self, path):
        torch.save({"model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, path)

    def load(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])

batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
print(twinrun.check(Training, batches))
```

twinrun runs the checks that fit this class and finds the bug:

```
  ok    same twice      Running it twice gives exactly the same model.
  ok    weights move    All weights are being trained.
  ok    old gradients   No gradients are left over from earlier steps.
  ok    loss goes down  Trained on a single batch, the loss goes down.
  FAIL  restart         Resuming from a checkpoint gives a different model if you stop after
                        steps 1 to 10. Not restored: learning rate schedule
                        (scheduler.last_epoch, scheduler.step_count and scheduler.last_lr[0]).
                        The weights are off by up to 19% of what training changed (rounding
                        alone: 0.000065%).
  ok    broken batch    One batch with NaN gradients turns all weights into NaN, but you would
                        notice: the loss is NaN too.
  note  running longer  If you train longer than planned, the learning rate goes up again: 0 at
                        step 12, 0.01 at step 24.

  1 problem found (21 runs compared in 0.8 s). Not tested here: evaluating.
```

**The bug:** `save()` and `load()` forget the scheduler, so the learning rate schedule starts over every time you resume.

`FAIL` means that twinrun found a problem. `note` is something worth knowing.

**What to put in your class:**

| Method | What it does |
|---|---|
| `__init__()` | Creates the model, the optimizer and the scheduler |
| `step(batch)` | Trains on one batch and returns the loss |
| `save(path)` and `load(path)` | Save and load a checkpoint *(optional)* |
| `evaluate()` | Returns your validation score *(optional)* |
| `next_batch()` | Gets the next batch from your data loader *(optional, replaces `batches`)* |

Use a tiny model and about 12 small batches. That is enough to test your code.

### Already using a trainer?

Then you don't need a class. Give twinrun a function that creates your trainer:

```python
# Transformers and TRL
twinrun.check(lambda: Trainer(model=make_model(), args=make_args(), train_dataset=data))

# Lightning
twinrun.check(lambda: (
    lightning.Trainer(max_epochs=2),
    MyModule(),
    DataLoader(data, batch_size=4, shuffle=True),
))

# Keras (tests train_on_batch, save and load_model)
twinrun.check(lambda: make_compiled_model(), batches)

# Only a PyTorch optimizer
twinrun.check_optimizer(lambda params: MyOptimizer(params, lr=0.001))
```

### Using a coding agent?

Tell it to read [AGENTS.md](AGENTS.md). It explains how to connect twinrun to your code and how to read the results.

## What it checks

| Check | Question |
|---|---|
| `restart` | If I save and resume, do I get the same model? |
| `accumulation` | Do 4 small batches give the same result as 1 big batch? |
| `batch order` | Does every batch contribute to the update, or only the last one? |
| `evaluating` | Does running an evaluation change the training? Is dropout switched off for it? |
| `broken batch` | Can one batch with NaN ruin the model without you noticing? |
| `old gradients` | Are there gradients left over from earlier steps? |
| `weights move` | Is every layer being trained? |
| `loss goes down` | Can the model learn a single batch? |
| `precision` | Do small updates get lost in 16-bit weights? |
| `data order` | Is the data shuffled? Does every worker load different batches? |
| `running longer` | What happens to the learning rate if I train longer than planned? |
| `best model` | Is the "best model" really the best one? *(only for the Transformers `Trainer`)* |
| `same` | Does a setting that shouldn't matter, like `compile=True`, change the result? |
| `different` | Does a setting that should matter do anything at all? |

Most checks run on their own. `accumulation` and `batch order` need `accumulate=4`, and `same` and `different` need the settings
you want to compare. [AGENTS.md](AGENTS.md) shows how.

## How well does it work?

- It finds **50 bugs in 12 libraries**. We found no earlier report of 22 of them.
- It finds **all 7 bugs** we rebuilt from the [TrainCheck paper](https://arxiv.org/abs/2506.14813), which lists 20 real silent training bugs.
- A coding agent used it on SpeechBrain and **found 4 bugs**. One of them is in the list.
- **False alarms are rare:** 6 in 420 tests with the optimizers of PyTorch, timm and pytorch-optimizer.

## What it can't find

- Mistakes that are in both runs, like wrong labels or a wrong loss function
- Bugs that only show up on several GPUs, with a big model, or after thousands of steps
- Bugs in training code that gives a different result on every run, even with the same random seed

## Related work

[TrainCheck](https://arxiv.org/abs/2506.14813), [Plumbline](https://arxiv.org/abs/2611.13393), [resumecheck](https://github.com/zq9hlt0/resumecheck)

---

Created by [ely2ba](https://github.com/ely2ba), with Claude Code as the coding assistant. Apache 2.0 license.
