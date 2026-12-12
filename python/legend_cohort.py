"""Ordered campaign cohort shared by Legend training and model evaluation."""

COHORT = 'dagger-ablation-10k-heldout-v1'
SEED_BASE = 85_000_000_000_000
EPISODES = 10_000


def cohort_seeds():
    return list(range(SEED_BASE, SEED_BASE + EPISODES))


def valid_eval_count(count):
    """Only the full cohort or a small, explicitly requested smoke diagnostic."""
    return count == EPISODES or 1 <= count < 256
