"""save_state() in the middle of an update doesn't save the gradients that were accumulated so far."""
import torch
from accelerate import Accelerator

import twinrun

LINK = "https://github.com/huggingface/accelerate/issues/4503"
SHOWS = "restart"


class Training:
    def __init__(self):
        self.accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
        model = torch.nn.Linear(6, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        self.model, self.optimizer = self.accelerator.prepare(model, optimizer)

    def step(self, batch):
        x, y = batch
        with self.accelerator.accumulate(self.model):
            self.accelerator.backward(((self.model(x) - y) ** 2).mean())
            self.optimizer.step()
            self.optimizer.zero_grad()

    def save(self, path):
        self.accelerator.save_state(path)

    def load(self, path):
        self.accelerator.load_state(path)


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(9)]
    return twinrun.check(Training, batches, accumulate=3)


if __name__ == "__main__":
    print(check())
