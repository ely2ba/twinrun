"""One accumulate() block for each of two networks, as in a GAN: with an even number of steps, the first is hardly trained.

All blocks count together. With an even number of batches per update, the block of the first network is never the last one."""
import torch
from accelerate import Accelerator

import twinrun

LINK = "https://github.com/huggingface/accelerate/issues/668"
SHOWS = "weights move"


class Training:
    def __init__(self, accumulate=4):
        self.accelerator = Accelerator(cpu=True, gradient_accumulation_steps=accumulate)
        self.networks = [torch.nn.Linear(6, 1) for _ in range(2)]
        self.optimizers = [self.accelerator.prepare(torch.optim.SGD(n.parameters(), lr=0.1)) for n in self.networks]

    def step(self, batch):
        for network, optimizer in zip(self.networks, self.optimizers):
            with self.accelerator.accumulate(network):
                loss = torch.nn.functional.mse_loss(network(batch[0]), batch[1])
                self.accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches, accumulate=4)


if __name__ == "__main__":
    print(check())
