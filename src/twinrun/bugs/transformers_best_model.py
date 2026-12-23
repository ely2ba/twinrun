"""load_best_model_at_end=True often doesn't give you the best model if you evaluate more often than you save.

If the best evaluation falls on a step that isn't saved, the checkpoint that was the best one before still counts as the best. If
there is none, nothing is loaded at the end."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/huggingface/transformers/pull/39560"          # noticed there in passing, closed without a fix
SHOWS = "best model"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": (ids := torch.randint(64, (12,), generator=random)), "labels": ids} for _ in range(48)]


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=4, use_cpu=True, num_train_epochs=1,
                    learning_rate=1e-3, report_to=[], eval_strategy="steps", eval_steps=100, save_strategy="steps", save_steps=500,
                    load_best_model_at_end=True)                          # allowed: save_steps is a multiple of eval_steps
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2))
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data, eval_dataset=data[:4])


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
