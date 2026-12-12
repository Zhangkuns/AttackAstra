"""Ordered campaign cohort shared by Legend training and model evaluation."""

COHORT = 'dagger-ablation-10k-heldout-v1'
SEED_BASE = 85_000_000_000_000
EPISODES = 10_000


def cohort_seeds():
    return list(range(SEED_BASE, SEED_BASE + EPISODES))
