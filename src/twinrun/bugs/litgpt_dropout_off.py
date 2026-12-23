"""LoRA finetuning with short texts: the first evaluation switches dropout off for the rest of the training."""
from pathlib import Path
from types import SimpleNamespace

import torch
from lightning import Fabric
from litgpt.args import EvalArgs, TrainArgs
from litgpt.data.base import get_sft_collate_fn
from litgpt.finetune import lora
from litgpt.lora import GPT, Config, mark_only_lora_as_trainable
from litgpt.prompts import Default

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/Lightning-AI/litgpt/issues/2399"
SHOWS = "same"

lora.Tokenizer = lambda folder: SimpleNamespace(encode=lambda text, device: torch.arange(8), eos_id=0)


class Training:
    def __init__(self, evaluate_every=1000):
        self.fabric = Fabric(accelerator="cpu", devices=1)
        self.train = TrainArgs(global_batch_size=4, micro_batch_size=4, save_interval=None, log_interval=1000, epochs=9,
                               max_steps=6)
        self.eval = EvalArgs(interval=evaluate_every, max_new_tokens=100, max_iters=1)
        model = GPT(Config(block_size=128, padded_vocab_size=32, n_layer=1, n_head=2, n_embd=16, lora_r=4, lora_alpha=8,
                           lora_dropout=0.05, lora_query=True, lora_value=True))
        mark_only_lora_as_trainable(model)
        self.model = self.fabric.setup(model)
        self.optimizer = self.fabric.setup_optimizers(torch.optim.AdamW(model.parameters(), lr=0.01))

    def step(self, rows):                          # one step is a whole run of litgpt's own training loop
        data = self.fabric.setup_dataloaders(torch.utils.data.DataLoader(rows, 4, collate_fn=get_sft_collate_fn()))
        texts = SimpleNamespace(prompt_style=Default(), test_dataset=SimpleNamespace(data=[{"instruction": "Hello"}]))
        out = Path(folder())
        self.model.train()
        lora.fit(self.fabric, self.model, self.optimizer, torch.optim.lr_scheduler.ConstantLR(self.optimizer, 1.0), data, data, 1,
                 out, out, self.train, self.eval, texts)


def check():
    random = torch.Generator().manual_seed(0)
    texts = [torch.randint(32, (12,), generator=random) for _ in range(48)]
    rows = [{"input_ids": t, "labels": t, "token_counts": {"raw": len(t), "raw_plus_prompt_template": len(t)}} for t in texts]
    return twinrun.check(Training, [rows[:24], rows[24:]], same=[{"evaluate_every": 2}])


if __name__ == "__main__":
    print(check())
