# AttackAstra Agent Guidelines

## Swarm Model Policy

When running `/swarm` in this repository:
- Keep the coordinator (main thread) on Neon; do not switch the coordinator model unless asked or out of quota.
- Spawn all task workers and eval/verifier workers with `model: "agy-ext-gpt62sol-high"` (`GPT-6.2-Sol (High)`).
