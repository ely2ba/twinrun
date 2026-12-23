"""Calling train() a second time after unfreezing some layers doesn't train these layers."""
import torch
from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = None
SHOWS = "weights move"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": torch.randint(3, 60, (12,), generator=random), "labels": i % 2} for i in range(16)]


class Training:
    """One step here is one call of train(). The first one trains the new head only, the others the whole model."""

    def __init__(self):
        self.model = BertForSequenceClassification(BertConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                                                              num_hidden_layers=1, num_attention_heads=2))
        self.model.bert.requires_grad_(False)
        args = TrainingArguments(output_dir=folder(), max_steps=2, learning_rate=1e-2, use_cpu=True, report_to=[],
                                 save_strategy="no", logging_strategy="no", disable_tqdm=True)
        self.trainer = Trainer(model=self.model, args=args, train_dataset=data)

    def step(self, batch, i):
        self.model.bert.requires_grad_(i > 0)
        self.trainer.train()


def check():
    return twinrun.check(Training, batches=[0, 1, 2])


if __name__ == "__main__":
    print(check())
