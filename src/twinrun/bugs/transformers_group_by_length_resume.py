"""train_sampling_strategy="group_by_length": if you resume in the middle of the second epoch or later, some examples are used
twice and others never."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = None
SHOWS = "restart"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": (ids := torch.randint(64, (12,), generator=random)), "labels": ids} for _ in range(24)]


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=4, use_cpu=True, num_train_epochs=2,
                    learning_rate=1e-3, report_to=[], train_sampling_strategy="group_by_length")
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2))
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data)


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
