"""Gradient accumulation gave wrong gradients for texts of different lengths, because the loss was averaged per micro-batch."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/huggingface/transformers/pull/34191"
SHOWS = "accumulation"

random = torch.Generator().manual_seed(0)
data = []
for i in range(48):
    ids, length = torch.randint(3, 60, (12,), generator=random), 3 + i * 5 % 9
    data.append({"input_ids": ids, "attention_mask": (torch.arange(12) < length).long(),
                 "labels": torch.where(torch.arange(12) < length, ids, -100)})


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=2, gradient_accumulation_steps=4, use_cpu=True,
                    num_train_epochs=1, learning_rate=0.01, report_to=[])
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2))
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data)


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
