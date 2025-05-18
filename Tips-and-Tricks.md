# Tips and Tricks

- Apple Silicon best practices: MLX and PyTorch support GPU (MPS) on Apple chips. To reduce memory usage on Mac, use smaller `--batch-size` or lower precision. The default precision is bfloat16 on MLX which is often optimal. If memory is tight, turn on gradient checkpointing:

`--grad-checkpoint`

This trades compute for memory by recomputing activations during backprop . It can allow larger batches on small-memory devices.

- Logging with WandB or TensorBoard: Use the `--report-to wandb` flag (after logging in to Weights & Biases) to track losses and metrics in real time. This is optional but helpful for monitoring training and generating plots.
- Resume training: You can checkpoint and resume LoRA runs by saving adapter weights.

## Example:

```shell
mlx_lm_lora.train \
  --model ... \
  --train \
  --data ... \
  --resume-adapter-file adapters/previous-run.safetensors
```

The `--resume-adapter-file` flag reloads a saved adapter and continues training. This is useful if training is interrupted or you want to continue tuning a model.

- Gradient checkpointing: As noted, use `--grad-checkpoint` to save memory . This is especially useful for larger models (7B+) or longer sequences.
- General: Use `--iters` or `--epochs` to control training duration. Monitor GPU/RAM usage; if you hit out-of-memory, reduce batch size, enable checkpointing, or use `--grad-checkpoint`. To experiment quickly, use smaller models or fewer iters.
- Optimizers: Besides Adam/AdamW, you can try `--optim qhadam` (quasi-hyperbolic Adam) or `--optim muon`. These are MLX’s native optimizers that may yield faster convergence on Apple hardware.

In summary, MLX-LM-LORA provides flexible commands for a variety of training schemes. Use the examples above as a starting point, and adjust arguments (learning rate, batch size, etc.) as needed for your data and model. Each mode has specific flags, and you can always run mlx_lm_lora.train `--help` for full CLI documentation.

Sources: Official MLX-LM-LORA documentation and papers on DPO, ORPO, CPO, GRPO, and LoRA/DoRA. Each section above links to the relevant academic references.