"""The last loop in the guide "Gradient synchronization" only uses the last batch of every update."""
import torch
from accelerate import Accelerator

import twinrun

LINK = "https://github.com/huggingface/accelerate/issues/3836"
SHOWS = "accumulation"


class Training:
    """The last loop of docs/source/concept_guides/gradient_synchronization.md. The first zero_grad() does nothing for three
    batches and then, on the fourth, clears what they had collected."""

    def __init__(self, accumulate=4):
        self.accelerator = Accelerator(cpu=True, gradient_accumulation_steps=accumulate)
        model = torch.nn.Linear(6, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        self.model, self.optimizer = self.accelerator.prepare(model, optimizer)

    def step(self, batch):
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()
            inputs, targets = batch
            outputs = self.model(inputs)
            loss = torch.nn.functional.mse_loss(outputs, targets)
            self.accelerator.backward(loss)
            self.optimizer.step()
            self.optimizer.zero_grad()


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches, accumulate=4)


if __name__ == "__main__":
    print(check())
