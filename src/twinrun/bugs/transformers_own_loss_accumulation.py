"""Gradient accumulation over 4 batches makes the gradients of BERT classifiers 4 times too big."""
import torch
from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/huggingface/transformers/issues/49978"
SHOWS = "accumulation"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": torch.randint(3, 60, (12,), generator=random), "labels": i % 2} for i in range(96)]


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=2, gradient_accumulation_steps=4, use_cpu=True,
                    num_train_epochs=1, learning_rate=1e-3, report_to=[])
    model = BertForSequenceClassification(BertConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                                     num_attention_heads=2))
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data)


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
