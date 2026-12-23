"""Dynamic batching on one GPU: every epoch gets the same batches in the same order, even with shuffle=True.

fit() only tells the samplers that it made itself when a new epoch begins. A DynamicBatchSampler that you pass in isn't told,
so shuffle=True and batch_ordering="random" draw the same random numbers in every epoch.

This file also shows how to test a library that owns its loop: fit() runs in a thread and waits at a few places."""
import logging
import os
import threading
from pathlib import Path

import speechbrain
import torch
from speechbrain.dataio.dataset import DynamicItemDataset
from speechbrain.dataio.sampler import DynamicBatchSampler
from speechbrain.utils.checkpoints import Checkpointer
from speechbrain.utils.epoch_loop import EpochCounter

import twinrun
from twinrun.bugs import folder

LINK = None
SHOWS = "restart"

logging.getLogger("speechbrain").setLevel(logging.CRITICAL)
random = torch.Generator().manual_seed(0)
speech = {str(i): {"x": torch.randn(n, 3, generator=random), "duration": n}
          for i, n in enumerate(torch.randint(2, 9, (14,), generator=random).tolist())}


class Brain(speechbrain.Brain):
    def compute_forward(self, batch, stage):
        return self.modules.model(batch.x.data)

    def compute_objectives(self, out, batch, stage):
        return (out - batch.x.data.sum(-1, keepdim=True)).square().mean()

    # These three methods are called by fit() itself.
    def on_fit_start(self):
        super().on_fit_start()                                     # makes the optimizer and loads the newest checkpoint
        self.wait("ready")

    def fit_batch(self, batch):
        self.batch = batch
        self.wait("batch drawn")
        self.loss = super().fit_batch(self.batch)
        return self.loss

    def _should_save_intra_epoch_ckpt(self, *args):
        self.wait("batch done")
        return False

    def wait(self, place):
        self.place = place
        self.arrived.release()
        self.go.acquire()


class Training:
    def __init__(self):
        data, epochs, model = DynamicItemDataset(speech, output_keys=["id", "x"]), EpochCounter(20), torch.nn.Linear(3, 1)
        batches = DynamicBatchSampler(data, max_batch_length=16, num_buckets=2, shuffle=True, batch_ordering="random")
        self.brain = Brain({"model": model}, lambda weights: torch.optim.Adam(weights, lr=0.01),
                           run_opts={"device": "cpu", "noprogressbar": True},
                           checkpointer=Checkpointer(folder(), {"model": model, "epochs": epochs}))
        self.brain.place, self.brain.go, self.brain.arrived = "", threading.Semaphore(0), threading.Semaphore(0)
        self.ended = None
        threading.Thread(target=self.fit, args=(epochs, data, batches), daemon=True).start()

    def fit(self, epochs, data, batches):
        self.brain.go.acquire()
        try:
            self.brain.fit(epochs, data, train_loader_kwargs={"batch_sampler": batches})
            self.ended = EOFError("fit() has ended")
        except Exception as error:
            self.ended = error
        self.brain.arrived.release()

    def until(self, place):
        """Lets fit() go on until it waits at this place."""
        while self.brain.place != place:
            if self.ended:
                raise self.ended
            self.brain.go.release()
            self.brain.arrived.acquire()

    def next_batch(self):
        self.until("batch drawn")
        return self.brain.batch

    def step(self, batch):
        self.until("batch drawn")                                  # also when twinrun repeats an old batch
        self.brain.batch = batch
        self.until("batch done")
        return self.brain.loss

    def save(self, path):
        os.mkdir(path)
        self.brain.checkpointer.checkpoints_dir = Path(path)
        self.brain._save_intra_epoch_ckpt()                        # what fit() does here with ckpt_interval_steps=1

    def load(self, path):
        self.brain.checkpointer.checkpoints_dir = Path(path)
        self.until("ready")


def check():
    return twinrun.check(Training, steps=24)


if __name__ == "__main__":
    print(check())
