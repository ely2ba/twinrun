"""Label smoothing with BART: the decoder gets the input instead of the target if both have the same length.

This happens with the default data collator. DataCollatorForSeq2Seq(tokenizer, model=model) avoids it."""
import torch
from transformers import BartConfig, BartForConditionalGeneration, Trainer, TrainingArguments

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/huggingface/transformers/issues/10452"      # where different lengths stop with an error
SHOWS = "same"

random = torch.Generator().manual_seed(0)
data = [{"input_ids": torch.randint(3, 60, (8,), generator=random), "labels": torch.randint(3, 60, (8,), generator=random)}
        for _ in range(48)]


def make(**change):
    settings = dict(output_dir=folder(), per_device_train_batch_size=4, use_cpu=True, num_train_epochs=1,
                    learning_rate=1e-3, report_to=[])
    model = BartForConditionalGeneration(BartConfig(
        vocab_size=64, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=32, dropout=0.0))
    return Trainer(model=model, args=TrainingArguments(**(settings | change)), train_dataset=data)


def check():
    return twinrun.check(make, same=[{"label_smoothing_factor": 1e-9}])    # next to no smoothing must change next to nothing


if __name__ == "__main__":
    print(check())
