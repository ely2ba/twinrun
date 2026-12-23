"""Resuming from a checkpoint doesn't restore most of the weights of ViT, LLaVA, Mixtral and other models."""
import torch
from transformers import Trainer, TrainingArguments, ViTConfig, ViTForImageClassification

import twinrun
from twinrun.bugs import folder

# Checkpoints are saved with the weights' older names, as on the hub. The Trainer reads them without translating these back,
# and only a line in the log says so. Reported for Qwen2.5-VL (issue 43701) and a mixture of experts (48805), both closed by a
# bot; a fix is waiting in pull request 49022. ViT and Swin are affected since 5.9.0.
LINK = "https://github.com/huggingface/transformers/issues/48805"
SHOWS = "restart"

random = torch.Generator().manual_seed(0)
data = [{"pixel_values": torch.randn(3, 16, 16, generator=random), "labels": i % 3} for i in range(32)]


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=4, use_cpu=True, num_train_epochs=1,
                    learning_rate=1e-3, report_to=[])
    model = ViTForImageClassification(ViTConfig(hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                                                image_size=16, patch_size=8, num_labels=3))
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data)


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
