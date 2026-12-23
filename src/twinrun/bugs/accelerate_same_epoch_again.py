"""If you leave an epoch early with `break`, the next epoch starts with the same batches again (datasets with set_epoch()).

This is the loop from the Hugging Face guide on streaming: call dataset.set_epoch(epoch), and leave the epoch with `break`. The
prepared loader calls set_epoch() once more with its own count, which only goes up when an epoch runs to its end."""
import torch
from accelerate import Accelerator

import twinrun

LINK = None
SHOWS = "data order"


class Stream(torch.utils.data.IterableDataset):
    """Shuffles like a streaming dataset after .shuffle(seed): the order follows from seed + epoch."""
    epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        yield from torch.randperm(1000, generator=torch.Generator().manual_seed(42 + self.epoch)).unsqueeze(1) / 1000


class Training:
    def __init__(self):
        self.stream = Stream()
        self.model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        loader = torch.utils.data.DataLoader(self.stream, batch_size=4)
        self.optimizer, self.loader = Accelerator(cpu=True).prepare(optimizer, loader)
        self.batches = self.epochs()

    def epochs(self):
        for epoch in range(100):
            self.stream.set_epoch(epoch)
            for i, batch in enumerate(self.loader):
                yield batch
                if i == 2:
                    break

    def next_batch(self):
        return next(self.batches)

    def step(self, x):
        self.optimizer.zero_grad()
        torch.nn.functional.mse_loss(self.model(x), x).backward()
        self.optimizer.step()


def check():
    return twinrun.check(Training)


if __name__ == "__main__":
    print(check())
