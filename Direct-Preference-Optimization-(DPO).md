# DPO Mode

Direct Preference Optimization (DPO) is a preference-based fine-tuning algorithm that aligns LLMs to human judgments without an explicit reward model. It reframes RLHF as a classification problem, optimizing a simple loss to prefer chosen responses over rejected ones. DPO is stable and efficient, avoiding costly sampling during training.
- Use case: Aligning a model to pairwise preference data (e.g. yes/no quality judgments, or human-labeled “chosen” vs “rejected” responses).
- How it works: You need a dataset of prompts each with a “chosen” response and a “rejected” response. DPO applies a specialized loss that encourages the model to rate the chosen output higher than the rejected one. It introduces a temperature parameter --beta controlling preference sharpness. (A higher beta makes the model stronger prefer the chosen output).
- Key CLI args: Use `--train-mode dpo`. Required args: `--beta <value> (default 0.1)` and optionally `--dpo-cpo-loss-type (e.g. “sigmoid” or “hinge” loss)`, `--delta (hinge margin)`, and `--reference-model-path (path to a reference model if used)`.
- Data format: JSONL with fields "prompt", "chosen", "rejected" (and optional "system" or a numeric "preference_score").

### Example:

```json
{"prompt": "Translate to French: Hello world", "chosen": "Bonjour le monde", "rejected": "Salut monde"}
```

## Example:

```shell
mlx_lm_lora.train \
  --model mlx-community/Josiefied-Qwen3-8B-abliterated-v1-4bit \
  --train \
  --train-mode dpo \
  --data mlx-community/Human-Like-DPO \
  --beta 0.5
```

This performs DPO using the given preference data. The `--beta 0.5` sets the logistic temperature. All DPO-specific flags (`--beta`, `--dpo-loss-type`, `--delta`) control the loss shape.

Cited: Rafailov et al. (2023) introduce DPO as a lightweight, classification-based preference tuning method that “is stable, performant, and computationally lightweight, eliminating the need for sampling from the LM during fine-tuning” .