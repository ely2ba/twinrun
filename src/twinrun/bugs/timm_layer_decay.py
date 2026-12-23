"""layer_decay does nothing unless you also use a scheduler from timm.

create_optimizer_v2(model, layer_decay=0.7) only stores the factor for each layer. The rates stay the same, although its
documentation says that they are scaled. timm's own training script isn't affected."""
import timm.optim
import torch

import twinrun

LINK = "https://github.com/huggingface/pytorch-image-models/pull/2532"
SHOWS = "different"


class Training:
    def __init__(self, layer_decay=0.7):
        self.model = timm.models.VisionTransformer(img_size=16, patch_size=8, embed_dim=16, depth=2, num_heads=2, num_classes=3)
        self.optimizer = timm.optim.create_optimizer_v2(self.model, "adamw", lr=0.01, layer_decay=layer_decay)
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, 12)

    def step(self, batch):
        x, y = batch
        torch.nn.functional.cross_entropy(self.model(x), y).backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.schedule.step()


def check():
    batches = [(torch.randn(4, 3, 16, 16), torch.randint(3, (4,))) for _ in range(12)]
    return twinrun.check(Training, batches, different=[{"layer_decay": 0.1}])


if __name__ == "__main__":
    print(check())
