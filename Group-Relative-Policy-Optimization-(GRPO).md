GRPO Mode

Group Relative Policy Optimization (GRPO) is an RL-based fine-tuning method designed to improve reasoning by comparing groups of outputs . For each prompt, the model generates multiple completions (a group), and GRPO rewards the model for ranking those completions correctly relative to a reference answer. It uses no learned critic; instead it computes a baseline reward from the group itself, which saves memory.
- Use case: Tasks where you can batch prompts and want to optimize a relative score (e.g. math problems, coding problems) by generating several attempts and learning which are better. Good for large improvements in tasks like math reasoning.
- How it works: For each prompt with reference answer, the model generates a group of k completions (`--group-size` k). It scores each by comparing to the reference (e.g. via accuracy or reward). GRPO then updates the model policy with a PPO-style loss but uses the group’s average reward as the baseline (no critic network). This reduces extra model usage.
- Key CLI args: Use `--train-mode grpo`. Must set `--group-size <n>` (number of responses per prompt). Also set `--beta` (KL penalty) and -`-epsilon` (PPO clipping). Optionally `--max-completion-length` to limit generation.
- Data format: JSONL with "prompt" and "answer" fields. Each entry should include the correct answer (for scoring).

## Example:

mlx_lm_lora.train \
  --model mlx-community/Josiefied-Qwen3-8B-abliterated-v1-4bit \
  --train \
  --train-mode grpo \
  --data Goekdeniz-Guelmez/gsm8k-dev-mlx \
  --group-size 4 \
  --beta 0.2

This fine-tunes using GRPO on GSM8K. The model will generate 4 answers per problem and learn from their relative accuracy.

Cited: Shao et al. (2024) describe GRPO as a PPO-like method “of Proximal Policy Optimization” that “foregoes the critic model, instead estimating the baseline from group scores, significantly reducing training resources”.