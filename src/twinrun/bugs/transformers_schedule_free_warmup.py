"""warmup_steps=0.05 with schedule-free AdamW: instead of a warmup over 5% of the training, the first update is 20 times too big."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = None
SHOWS = "same"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": (ids := torch.randint(64, (12,), generator=random)), "labels": ids} for _ in range(48)]


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=4, use_cpu=True, num_train_epochs=1,
                    learning_rate=1e-3, report_to=[], optim="schedule_free_adamw", lr_scheduler_type="constant",
                    warmup_steps=0.25)                                     # a quarter of 12 updates ...
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2))
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data)


def check():
    return twinrun.check(make, same=[{"warmup_steps": 3}])                 # ... is 3


if __name__ == "__main__":
    print(check())
