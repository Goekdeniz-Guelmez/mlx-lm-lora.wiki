# DoRA (Training Type)

DoRA (Weight-Decomposed LoRA) is an extension of LoRA that decomposes each weight into magnitude and direction components. It then applies a LoRA-style update only to the direction part, aiming to narrow the accuracy gap with full fine-tuning. In other words, DoRA learns directional updates to the weights while keeping magnitude fixed. This often boosts performance and stability compared to plain LoRA.
- Typical use cases: When LoRA does not reach full-FT performance and you want a middle-ground method. DoRA can be especially useful on tasks requiring the capacity of full fine-tuning (e.g. vision, or when fine-tuning very strong LLMs).
- How it works: DoRA first decomposes a pre-trained weight matrix W into \|W\| (magnitude) and W/\|W\| (direction). It then applies a LoRA update to the direction component only . This yields better learning capacity with no extra inference cost.
- Command-line: Set `--train-type dora`.

## Example:

```shell
mlx_lm_lora.train \
  --model mlx-community/Josiefied-Qwen3-8B-abliterated-v1-4bit \
  --train \
  --train-type dora \
  --data mlx-community/wikisql \
  --iters 500
```

This runs DoRA fine-tuning on the given dataset.