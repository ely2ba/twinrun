# All 50 bugs

These are real bugs in popular training libraries. None of them raises an error. Each one links to a short script that shows it
on your own computer:

```bash
twinrun                                        # tests all of them, takes a few minutes
twinrun keras                                  # tests only the ones in Keras
python -m twinrun.bugs.keras_dataset_workers   # runs one script and prints the full report
```

Tested with the latest releases on December 23, 2026. "Not yet" means that we found no earlier report.

**Jump to:** [Transformers](#transformers) · [Accelerate](#accelerate) · [PyTorch](#pytorch) · [Lightning](#lightning) ·
[Keras](#keras) · [Optax](#optax) · [Others](#others) · [Already fixed](#already-fixed)

## Transformers

| Bug | Reported? |
|---|---|
| [Resuming from a checkpoint](src/twinrun/bugs/transformers_renamed_weights.py) doesn't restore most of the weights of ViT, Swin, DETR, LLaVA, Qwen2.5-VL, Gemma 3 with images, Mixtral and others. With ViT-Small, 98% of the weights are missing. `load_best_model_at_end` has the same problem. The only hint is a line about missing keys in the log. | [Yes](https://github.com/huggingface/transformers/issues/48805), [fix](https://github.com/huggingface/transformers/pull/49022) open |
| [`load_best_model_at_end=True`](src/twinrun/bugs/transformers_best_model.py) often gives you an older checkpoint or the last model instead of the best one. This happens when you evaluate more often than you save. | [Mentioned once](https://github.com/huggingface/transformers/pull/39560) |
| [Gradient accumulation](src/twinrun/bugs/transformers_own_loss_accumulation.py) makes the gradients of BERT classifiers too big. With 4 steps they are 4 times too big. The same happens with most models that compute their own loss. | [Yes](https://github.com/huggingface/transformers/issues/49978) |
| [`train_sampling_strategy="group_by_length"`](src/twinrun/bugs/transformers_group_by_length_resume.py): if you resume in the middle of the second epoch or later, some examples are used twice and others are skipped. | Not yet |
| [Calling `train()` a second time](src/twinrun/bugs/transformers_second_train.py) after unfreezing some layers doesn't train these layers. The Trainer keeps using its first optimizer, which doesn't include them. | Not yet |
| [`torch_compile=True` with label smoothing](src/twinrun/bugs/transformers_compile_label_smoothing.py) teaches a language model to repeat its input instead of predicting the next token. | Not yet |
| [`warmup_steps=0.05` with schedule-free AdamW](src/twinrun/bugs/transformers_schedule_free_warmup.py) should warm up for 5% of the training. Instead, the first update is 20 times too big. | Not yet |
| [Half precision by default](src/twinrun/bugs/transformers_half_precision_by_default.py): Transformers 5 loads most language models in bfloat16. At learning rates up to about 2e-5, most of their weights then never change. At the default of 5e-5, it is still half of them. | [Yes](https://github.com/huggingface/transformers/issues/50581) |
| [Label smoothing with BART](src/twinrun/bugs/transformers_bart_label_smoothing.py): with the default data collator, the decoder gets the input instead of the target if both have the same length. | [Yes](https://github.com/huggingface/transformers/issues/10452) |

## Accelerate

| Bug | Reported? |
|---|---|
| [The last loop of the official guide](src/twinrun/bugs/accelerate_guide_loop.py) on [gradient synchronization](https://huggingface.co/docs/accelerate/concept_guides/gradient_synchronization) only uses the last batch of every update. The others are thrown away. | [Yes](https://github.com/huggingface/accelerate/issues/3836) |
| [Automatic checkpoint names](src/twinrun/bugs/accelerate_checkpoint_names.py) with `total_limit` start at 0 again after a restart. The next restart then loads an old checkpoint. | [Yes](https://github.com/huggingface/accelerate/issues/4614), closed without a fix |
| [`save_state()` in the middle of an update](src/twinrun/bugs/accelerate_midwindow.py) doesn't save the gradients that were accumulated so far. | [Yes](https://github.com/huggingface/accelerate/issues/4503) |
| [The learning rate schedule in the official example](src/twinrun/bugs/accelerate_schedule_length.py) goes down far too slowly with gradient accumulation, and never reaches its end. | [Yes](https://discuss.huggingface.co/t/bug-when-using-gradient-accumulation-with-accelerate/170057) |
| [Two networks with one `accumulate()` block each](src/twinrun/bugs/accelerate_two_networks.py), as in a GAN: with an even number of accumulation steps, the first network is hardly trained at all. | [Yes](https://github.com/huggingface/accelerate/issues/668) |
| [Leaving an epoch early with `break`](src/twinrun/bugs/accelerate_same_epoch_again.py): the next epoch starts with the same batches again. This affects datasets with `set_epoch()`. | Not yet |

## PyTorch

| Bug | Reported? |
|---|---|
| [Lion](src/twinrun/bugs/lion_one_bad_batch.py) (in timm and pytorch-optimizer): after one batch with NaN gradients, the model never learns again. The weights don't become NaN, so nothing looks wrong. | Not yet |
| [`AveragedModel` in bfloat16](src/twinrun/bugs/torch_average_half_precision.py): with an EMA decay of 0.999, most of the averaged weights never change. | Not yet |
| [Gradient clipping](src/twinrun/bugs/torch_clip_used_up_filter.py) does nothing if you pass it the same `filter(...)` as the optimizer. A filter can only be read once, and the optimizer has already done that. | Not yet, but it was in [two diffusers scripts](https://github.com/huggingface/diffusers/issues/15178) |
| [Fused SGD with momentum](src/twinrun/bugs/torch_fused_sgd_skipped_start.py) reads uninitialized memory if the loss scaler skips the very first update. | [Yes](https://github.com/pytorch/pytorch/issues/201615) |
| [`ReduceLROnPlateau` with the learning rate as a tensor](src/twinrun/bugs/torch_tensor_learning_rate.py) lowers it too much: with 3 parameter groups, it is lowered 3 times instead of once. | Not yet |
| [Resuming `CosineAnnealingWarmRestarts` with `last_epoch`](src/twinrun/bugs/torch_last_epoch.py), as described in the documentation, continues with a wrong learning rate if the cycles get longer (`T_mult=2`). | Not yet |
| [`layer_decay` in timm](src/twinrun/bugs/timm_layer_decay.py) does nothing unless you also use a scheduler from timm. | [Yes](https://github.com/huggingface/pytorch-image-models/pull/2532) |

## Lightning

| Bug | Reported? |
|---|---|
| [`StochasticWeightAveraging`](src/twinrun/bugs/lightning_swa_never_started.py) gives you back the untrained model if `swa_epoch_start` is later than the last epoch. | [For a similar class](https://github.com/Lightning-AI/pytorch-lightning/issues/22328) |
| [`validate(ckpt_path=...)` before `fit()`](src/twinrun/bugs/lightning_validate_then_fit.py): early stopping continues from the old run, and stops the new one far too early. | Not yet |
| [`clip_gradients()` with `16-mixed`](src/twinrun/bugs/lightning_manual_clipping.py) in manual optimization clips far too hard, at the start 65,536 times, because the gradients are still multiplied by the loss scale. | [Yes](https://github.com/Lightning-AI/pytorch-lightning/issues/18089), open since 2023 |
| [`ReduceLROnPlateau` after a restart](src/twinrun/bugs/lightning_plateau_resume.py): every restart at the end of an epoch makes it forget one epoch, so the learning rate goes down too late. | [Yes](https://github.com/Lightning-AI/pytorch-lightning/issues/7637) |
| [Skipping a batch in 16-bit training](src/twinrun/bugs/lightning_skipped_batch.py) with `return None`: if it is the last batch before an update, the gradients of the other batches are lost too. | Not yet |

## Keras

| Bug | Reported? |
|---|---|
| [`PyDataset` with several workers](src/twinrun/bugs/keras_dataset_workers.py): the first `evaluate()` returns a wrong score, and the first `fit()` uses some batches twice and skips others. | Not yet |
| [`load_model()` after mixed precision training](src/twinrun/bugs/keras_mixed_precision_resume.py) loses the optimizer state and the loss scaling, unless you set the mixed precision policy again before loading. The only hint is a warning about skipped variables. | Not yet |
| [`PolynomialDecay`](src/twinrun/bugs/keras_polynomial_decay.py) with a fractional `power`, like 0.5, can return NaN at the end of the schedule (JAX backend). The next update turns every weight into NaN. | [Yes](https://github.com/keras-team/keras/issues/24711), fix in review |
| [LoRA after `load_model()`](src/twinrun/bugs/keras_lora_resume.py) can stop learning, because both LoRA matrices are set to zero. | Not yet |
| [`CosineDecay` with warmup](src/twinrun/bugs/keras_cosine_warmup.py): if you copy the example from the documentation, the learning rate stays at 0. The example sets the starting learning rate to `0`. It only works with `0.0`. | Not yet |
| [`use_ema` with gradient accumulation](src/twinrun/bugs/keras_average_accumulation.py): the average is updated after every micro-batch instead of once per update. | Not yet |
| [Adafactor](src/twinrun/bugs/keras_adafactor_relative_step.py) ignores `relative_step=False`. With a learning rate of 0.01, the steps get smaller and smaller after 10,000 updates. | Not yet |
| [`optimizer.set_weights()` in mixed precision](src/twinrun/bugs/keras_loss_scale_weights.py) doesn't restore Adam's step count and moments. | Not yet |

## Optax

| Bug | Reported? |
|---|---|
| [Adam in bfloat16](src/twinrun/bugs/optax_adam_half_precision.py): with the default `b2=0.999`, the average of the squared gradients can grow but never shrink. After a phase with large gradients, all updates stay too small. | [Yes](https://github.com/google-deepmind/optax/issues/1552) |
| [`clip_by_global_norm` in float16](src/twinrun/bugs/optax_clip_half_precision.py) sets the whole update to zero if the norm of the gradients is above 256. | [Yes](https://github.com/google-deepmind/optax/issues/1821) |
| [`apply_if_finite` inside `MultiSteps`](src/twinrun/bugs/optax_multisteps_stall.py): after one bad batch, all later updates are skipped. | [Fix](https://github.com/google-deepmind/optax/pull/1834) open |
| [Schedule-free optimizers with `warmup_steps=0`](src/twinrun/bugs/optax_zero_warmup.py) never change any weight. | [Fix](https://github.com/google-deepmind/optax/pull/1864) open |
| [Freezing weights with `masked`](src/twinrun/bugs/optax_partition_masked.py), as the documentation of `partition` says, doesn't freeze them. It moves them in the wrong direction. | Not yet |

## Others

| Library | Bug | Reported? |
|---|---|---|
| SpeechBrain | [Dynamic batching on one GPU](src/twinrun/bugs/speechbrain_dynamic_batches.py): every epoch gets the same batches in the same order, even with `shuffle=True`. | Not yet |
| Ultralytics | [YOLO classification with SGD](src/twinrun/bugs/ultralytics_classification_batch.py): with the default `batch=16`, every update is 4 times as big as with `batch=64`. | Not yet |
| LitGPT | [`micro_batch_size`](src/twinrun/bugs/litgpt_micro_batches.py) should only save memory, but it changes the result of finetuning. A micro-batch with few tokens counts as much as a full one. | [Yes](https://github.com/Lightning-AI/litgpt/issues/2346) |
| LitGPT | [LoRA finetuning with short texts](src/twinrun/bugs/litgpt_dropout_off.py): the first evaluation switches dropout off for the rest of the training. | [Yes](https://github.com/Lightning-AI/litgpt/issues/2399) |
| PEFT | [Resuming P-tuning](src/twinrun/bugs/peft_prompt_encoder_resume.py) continues with a new, untrained prompt encoder. | [Yes](https://github.com/huggingface/peft/issues/1247) |
| Ignite | [`EMAHandler`](src/twinrun/bugs/ignite_averaging_warmup.py) ignores the warmup you set if you give the average its own name. | [Fixed](https://github.com/pytorch/ignite/pull/3834), not released yet |

## Already fixed

twinrun still tests for these, because older versions have them.

| Library | Bug | Details |
|---|---|---|
| Transformers | [Gradient accumulation](src/twinrun/bugs/transformers_accumulation.py) gave wrong gradients for texts of different lengths, because the loss was averaged per micro-batch. | [PR 34191](https://github.com/huggingface/transformers/pull/34191) |
| PyTorch | [Fused SGD on the CPU](src/twinrun/bugs/torch_fused_sgd.py) didn't update most half precision weights. | [Issue 191763](https://github.com/pytorch/pytorch/issues/191763) |
| PyTorch | [Warmup with the learning rate as a tensor](src/twinrun/bugs/torch_warmup_resume.py): after a restart, the learning rate followed a different schedule. | [Issue 162359](https://github.com/pytorch/pytorch/issues/162359) |
| Keras | [Gradient accumulation](src/twinrun/bugs/keras_accumulation.py) clipped gradients and applied weight decay after every micro-batch instead of once per update. | [Issue 19990](https://github.com/keras-team/keras/issues/19990) |
