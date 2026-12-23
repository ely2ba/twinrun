"""micro_batch_size changes the result of finetuning. A micro-batch with few tokens counts as much as a full one."""
from pathlib import Path

import torch
from lightning import Fabric
from litgpt.args import EvalArgs, TrainArgs
from litgpt.data.base import get_sft_collate_fn
from litgpt.finetune import full
from litgpt.model import GPT, Config

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/Lightning-AI/litgpt/issues/2346"
SHOWS = "same"

full.Tokenizer = lambda folder: None               # only needed to print an example


class Training:
    def __init__(self, micro_batch_size=8):
        self.fabric = Fabric(accelerator="cpu", devices=1)
        self.train = TrainArgs(global_batch_size=8, micro_batch_size=micro_batch_size, save_interval=None, log_interval=1000,
                               epochs=9, max_steps=4)
        self.model = self.fabric.setup(GPT(Config(block_size=32, padded_vocab_size=32, n_layer=1, n_head=2, n_embd=16)))
        self.optimizer = self.fabric.setup_optimizers(torch.optim.SGD(self.model.parameters(), lr=0.1))

    def step(self, rows):                          # one step is a whole run of litgpt's own training loop
        data = torch.utils.data.DataLoader(rows, self.train.micro_batch_size, collate_fn=get_sft_collate_fn())
        schedule = torch.optim.lr_scheduler.ConstantLR(self.optimizer, 1.0)
        state = {"model": self.model, "optimizer": self.optimizer, "scheduler": schedule, "iter_num": 0, "step_count": 0}
        out = Path(folder())
        full.fit(self.fabric, state, *self.fabric.setup_dataloaders(data, data), 1, False, out, out, self.train,
                 EvalArgs(max_iters=1), None)


def check():
    random = torch.Generator().manual_seed(0)
    texts = [torch.randint(32, (4 + 3 * i % 20,), generator=random) for i in range(64)]
    rows = [{"input_ids": t, "labels": t, "token_counts": {"raw": len(t), "raw_plus_prompt_template": len(t)}} for t in texts]
    return twinrun.check(Training, [rows[:32], rows[32:]], same=[{"micro_batch_size": 2}])


if __name__ == "__main__":
    print(check())
