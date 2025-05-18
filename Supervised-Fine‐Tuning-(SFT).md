# Supervised Fine-Tuning (SFT)

This mode is the default supervised fine-tuning (SFT) mode. It simply minimizes the language modeling loss on your dataset (prompt and target). This is the standard training used for instruction tuning or base training when no preference or contrastive objectives are applied.
- Use case: Any supervised task (e.g. question answering, summarization) where you have target text to match.
- Algorithm: Minimize token-level cross-entropy (or optionally only on the completion). No policy gradient or preference signals.
- CLI args: Typically no extra flags are needed (this is the default if you don’t set a special `--train-mode`). You may use `--mask-prompt` to only apply loss on the assistant’s output.

## Example:

```shell
mlx_lm_lora.train \
  --model huggyllama/llama-2-7b-chat \
  --train \
  --train-mode normal \
  --data data/instruction_data.jsonl
```

This runs standard supervised fine-tuning (SFT) on the dataset. By default LoRA adapters are trained; you can also combine with `--train-type full` or `--train-type dora` if desired.