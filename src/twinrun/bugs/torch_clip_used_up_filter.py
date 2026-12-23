"""Gradient clipping does nothing if you pass it the same filter(...) as the optimizer.

A filter can only be read once, and the optimizer has already done that, so clip_grad_norm_ sees no gradients and returns 0.
PyTorch warns if this happens with a generator, but not with filter, map or itertools.chain, and Accelerate hides the warning in
every case. Two of diffusers' official training scripts ran without clipping because of this."""
import torch

import twinrun

LINK = "https://github.com/huggingface/diffusers/issues/15178"
SHOWS = "different"


class Training:
    """Only the last layer is trained, as in fine-tuning."""
    def __init__(self, max_grad_norm=1.0):
        self.max_grad_norm = max_grad_norm
        self.model = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
        self.model[0].requires_grad_(False)
        self.trainable = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = torch.optim.SGD(self.trainable, lr=0.1)

    def step(self, batch):
        x, y = batch
        torch.nn.functional.mse_loss(self.model(x), y).backward()
        torch.nn.utils.clip_grad_norm_(self.trainable, self.max_grad_norm)
        self.optimizer.step()
        self.optimizer.zero_grad()


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(12)]
    return twinrun.check(Training, batches, different=[{"max_grad_norm": 0.001}])


if __name__ == "__main__":
    print(check())
