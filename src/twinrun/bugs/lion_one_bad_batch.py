"""After one batch with NaN gradients, a model trained with Lion never learns again, because torch.sign(nan) is 0."""
from timm.optim import Lion

import twinrun

LINK = None
SHOWS = "broken batch"


def check():
    return twinrun.check_optimizer(lambda params: Lion(params, lr=0.001))


if __name__ == "__main__":
    print(check())
