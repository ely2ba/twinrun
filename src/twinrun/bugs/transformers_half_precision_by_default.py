"""Transformers 5 loads most language models in bfloat16. At learning rates up to 2e-5, most of their weights then never change."""
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/huggingface/transformers/issues/50581"
SHOWS = "precision"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": (ids := torch.randint(64, (12,), generator=random)), "labels": ids} for _ in range(48)]
published = folder()                       # a model stored in bfloat16, like most on the Hub


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=4, use_cpu=True, num_train_epochs=1,
                    learning_rate=2e-5, report_to=[], bf16=True)
    model = AutoModelForCausalLM.from_pretrained(published)                # dtype=torch.float32 avoids it
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data)


def check():
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(published)
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
