# Using twinrun from a coding agent

twinrun runs the same training several times, in ways that should give the same weights, and reports where they don't. Your
job is usually to write a small `Training` class around code that already exists, run the check, and find the cause of a FAIL.

## 1. Wrap the training

```python
import twinrun

class Training:
    def __init__(self, accumulate=4, workers=0):    # everything from scratch, like the top of the script, data loaders too
        self.model, self.optimizer, self.scheduler = ...
        self.accumulate = accumulate

    def next_batch(self): ...                       # exactly how the script gets its next batch
    def step(self, batch, i):                       # exactly what the script does with one batch; i counts batches from 0
        ...
        return loss                                 # without it some checks are left out
    def save(self, path): ...                       # exactly what the script writes into a checkpoint; path may become a folder
    def load(self, path): ...                       # exactly what the script does to resume; the object was just built anew
    def evaluate(self): return score                # only computes the score that the script gets when it evaluates

print(twinrun.check(Training, accumulate=4, steps=16))              # draws its data with next_batch()
print(twinrun.check(Training, batches, accumulate=4))               # or, without next_batch(), on batches you make up
```

- Copy the script's own code. Don't repair anything on the way: a missing line is what the check is looking for. If the script
  calls a function of a library for a part, call that function too, so that you test the library and not your copy.
- Keep the model, optimizer, schedule, scaler, averages and random generators as attributes (`self.…`). Lists, dicts and objects
  of the script's own classes are looked into as well. What only lives in a closure or a local variable can't be seen. If it
  matters, return it in a dict from a method `state()`.
- Build everything in `__init__`. What the script keeps outside, such as a global step counter, a generator or an iterator over
  the data, goes on in the next run where the last one stopped, and then two equal runs differ.
- What the script decides from a score, such as a plateau schedule, early stopping or keeping the best weights, belongs in
  `step()`, at the batch where the script does it. `evaluate()` needs data of its own, not the next batches of the training.
- When `load()` returns, everything has to be loaded. Some libraries only do that when training goes on.
- Prefer `next_batch()`, and get the data there, not in `step()`. Data that starts over after a restart is a common mistake, and
  it only shows this way. Keep the script's data loader, sampler and seeds, on a small made-up dataset, and take enough steps
  to go through it twice.
- Make it small: a tiny model, 12 to 16 batches of 2 to 8 examples, on the CPU, a few seconds in total. Give the batches
  different contents and, for text, different numbers of real tokens. With accumulation over k batches use 3k or 4k batches.
- If there is a schedule, let it end at the last batch, and work out its length the way the script does. Many scripts mix up
  batches and updates. `running longer` then asks for twice as many batches. If there can't be more, pass
  `skip=("running longer",)`.
- `save()` may write nothing at steps where the script wouldn't save. Restarts are only tested where there is a file.
- Reinforcement learning: the environment and its random numbers belong in the checkpoint as well. If the script doesn't save
  them, play a few batches in advance and pass them as `batches`. Using the same batches several times, as in PPO, is fine:
  pass `skip=("data order",)`.
- Only an optimizer or a schedule: `twinrun.check_optimizer(lambda params: MyOptimizer(params, lr=1e-3), make_scheduler)`.

For `accumulation` twinrun also calls `make(accumulate=1)` and hands it k batches joined into one. So `accumulate` must be an
argument of `make`, 1 must mean "off", and the schedule must have the same number of updates either way. Batches are joined along
their first dimension. If that isn't right, or if they aren't tensors, arrays, or tuples and dicts of them, pass `merge=`, a
function that joins a list of batches.

## 2. Try the settings

`same` and `different` build the training again with other arguments: `make(**change)`.

- `same=[{"workers": 2}, {"compile": True}, {"dtype": torch.bfloat16}]`: settings that must not change the result. Try every
  setting that is only there for speed or memory. Try the same thing said in two ways as well: a warm-up as a share and as a
  number of steps, an optimizer by name and by class, a tiny value and zero. For lower precision, twinrun measures how much
  rounding explains.
- `different=[{"weight_decay": 0.5}, {"max_grad_norm": 0.01}]`: settings that must change it. Try every option the script has,
  once, with a value far from the default. This finds options that are silently ignored.
- Bugs like to sit where two features meet. Repeat the run with the unusual options switched on: accumulation together with
  clipping, an average of the weights, mixed precision, label smoothing.

## 3. If the loop belongs to a library

- `transformers.Trainer`: let `make(**change)` build and return it, with the callbacks of the script, and pass `change` on to
  `TrainingArguments`. Leave out `batches`; it brings its own data. One step is one update here, so give it data for about 12
  updates and two epochs. It is saved and evaluated after every update, whatever you set, except where a check is about those
  settings.
- Lightning: return `(trainer, module, dataloader)`, all three built anew. A checkpoint is written after every batch and at the
  end of every epoch, but inside an epoch Lightning starts the data over, so the end of an epoch is what counts. Give it two
  epochs of 6 batches or more, and the callbacks of the script. `trainer.validate()` and `trainer.test()` aren't tested.
- Keras: return a compiled model and pass `batches`. That tests `train_on_batch`, `save` and `load_model`, not `fit()`.
- Any other loop that calls something for every batch, a hook or a method that you can override: run it in a thread that waits
  there, so that one step is one batch. Then everything can be tested, restarts too. `bugs/speechbrain_dynamic_batches.py`
  shows how. If the loop ends or fails, the waiting has to end as well.
- A loop that you can't stop: let one step be a whole call of the library's function, and one batch the small dataset for it.
  Compare settings with `same` and `different`. This is how `bugs/keras_dataset_workers.py` tests `fit()` and
  `bugs/litgpt_micro_batches.py` tests litgpt.
- JAX: keep `params` and `opt_state` as attributes and compile the update once per setting, outside the class. Compiling it
  anew in every run makes a check slow.

## 4. Read the result

- `FAIL` is a difference far above what rounding explains, or an error in `save()`, `load()`, `evaluate()` or under a setting.
  The text says when it happens and what was lost.
- Percentages are relative to how far training moved the weights. "Off by 20%" means that the two results differ by a fifth of
  that distance. "Rounding alone" is what a single rounding step at the start does to the same training.
- `note` is something true that may be fine. `skip` says what is missing for a check; `skip=("restart",)` leaves one out.
- "Random numbers that I can't switch off" is a clue if your training shouldn't have any: perhaps a part that should be frozen
  or evaluated still runs with dropout.
- "Rounding would hide differences below X%" means that the training is so sensitive that smaller mistakes can't be seen. Use
  float64, fewer steps, or a learning rate that moves the weights further.
- Find the cause before you report: read the code that writes or resets what the report names. Then show it in a short script
  that doesn't use twinrun and prints the two results side by side.
- Then ask whether it is meant to be like this. Look in the documentation and in the project's issues, closed ones too. A
  documented choice is not a bug, but it can still be the thing that is wrong in this training.

## What it can't see

- Mistakes that both runs share, such as a wrong label or a wrong loss.
- Evaluation that computes something else than training does, or a wrong number in a log.
- Problems that only appear on several GPUs.
- Global random states that a checkpoint forgets: every step gets fixed random numbers, so that runs can be compared at all.
  Generators that are attributes are seen.
- Small effects in training that isn't repeatable. The first check, `same twice`, tells you.
- Gradients that the loss of one network leaves in another one within the same step, as in a GAN without `detach()`.
- State that a library keeps for the whole process. Every run stands for a new start of the script, but it is the same process.
