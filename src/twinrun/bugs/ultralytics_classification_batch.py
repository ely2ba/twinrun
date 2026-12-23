"""YOLO classification with SGD: with the default batch=16, every update is 4 times as big as with batch=64.

The trainer adds up batches until it has seen 64 images. The other tasks multiply their loss by the batch size, so for them
that comes out right. The classification loss is an average, so every batch counts in full. With optimizer="auto", trainings
of more than 10,000 updates use MuSGD: there, only biases and batch norm get the factor. Shorter ones use AdamW, which divides
it out again."""
import os

import cv2
import numpy as np
from ultralytics.models.yolo.classify import ClassificationTrainer
from ultralytics.nn.tasks import ClassificationModel

import twinrun
from twinrun.bugs import folder

LINK = None
SHOWS = "same"

images, random = folder(), np.random.default_rng(0)
for part, n in ("train", 64), ("val", 2):
    for i in range(n):
        label = f"{images}/{part}/{'cat' if i % 2 else 'dog'}"
        os.makedirs(label, exist_ok=True)
        cv2.imwrite(f"{label}/{i}.png", random.integers(0, 255, (32, 32, 3), np.uint8))
settings = dict(model="tiny.yaml", data=images, epochs=1, imgsz=32, optimizer="SGD", lr0=1, warmup_epochs=0, auto_augment=None,
                erasing=0, fliplr=0, scale=0, hsv_h=0, hsv_s=0, hsv_v=0, device="cpu", workers=0, plots=False, val=False,
                verbose=False, project=folder())
network = {"nc": 2, "scales": {"n": [1, 1, 64]}, "backbone": [[-1, 1, "Conv", [8, 3, 2]]], "head": [[-1, 1, "Classify", ["nc"]]]}


class Trainer(ClassificationTrainer):
    def _model_train(self):
        self.model.eval()               # fixes batch norm, so that only the loss can depend on the batch size


class Training:
    """One epoch with the library's own trainer: 64 images, one update."""
    def __init__(self, batch=64):
        self.trainer = Trainer(overrides={**settings, "batch": batch})
        self.model = self.trainer.model = ClassificationModel(network, nc=2, verbose=False)

    def step(self, _):
        self.trainer.train()


def check():
    return twinrun.check(Training, range(1), same=[{"batch": 16}], skip=["running longer"])


if __name__ == "__main__":
    print(check())
