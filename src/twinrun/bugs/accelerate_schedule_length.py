"""The learning rate schedule in the official example goes down far too slowly with gradient accumulation.

The example gives the schedule the number of batches, and the guide says that this is right: "you would need to adjust the
number of steps [...] Accelerate automagically does this for you by default". But the schedule only moves once per update."""
import torch
from accelerate import Accelerator

import twinrun

LINK = "https://discuss.huggingface.co/t/bug-when-using-gradient-accumulation-with-accelerate/170057"
SHOWS = "accumulation"


class Training:
    """The loop of examples/by_feature/gradient_accumulation.py: 12 small batches, or 3 big ones without accumulation."""
    def __init__(self, accumulate=4):
        self.accelerator = Accelerator(cpu=True, gradient_accumulation_steps=accumulate)
        model = torch.nn.Linear(6, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        number_of_batches = 3 * accumulate
        schedule = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.0, total_iters=number_of_batches)
        self.model, self.optimizer, self.schedule = self.accelerator.prepare(model, optimizer, schedule)

    def step(self, batch):
        with self.accelerator.accumulate(self.model):
            loss = torch.nn.functional.mse_loss(self.model(batch[0]), batch[1])
            self.accelerator.backward(loss)
            self.optimizer.step()
            self.schedule.step()
            self.optimizer.zero_grad()


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches, accumulate=4)


if __name__ == "__main__":
    print(check())
