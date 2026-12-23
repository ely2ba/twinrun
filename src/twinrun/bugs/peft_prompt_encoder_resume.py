"""Resuming P-tuning continues with a new, untrained prompt encoder."""
import torch
from peft import PromptEncoderConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/huggingface/peft/issues/1247"
SHOWS = "restart"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": ids, "labels": ids} for ids in torch.randint(1, 32, (16, 8), generator=random)]
pretrained = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                                          num_attention_heads=2)).state_dict()


def make():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                                         num_attention_heads=2))
    model.load_state_dict(pretrained)
    model = get_peft_model(model, PromptEncoderConfig(task_type="CAUSAL_LM", num_virtual_tokens=2, encoder_hidden_size=8))
    return Trainer(model=model, train_dataset=data, args=TrainingArguments(
        folder(), per_device_train_batch_size=2, num_train_epochs=1, learning_rate=0.01, use_cpu=True, report_to=[]))


def check():
    return twinrun.check(make)


if __name__ == "__main__":
    print(check())
