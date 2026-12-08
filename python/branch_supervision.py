"""Preference labels from matched simulator continuations at a recorded decision."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from offline_data import ACTION_COUNT, Decision


@dataclass(frozen=True)
class BranchRoot:
    decision: Decision
    pairs: tuple[tuple[int, int], ...]


def branch_preferences(dataset, split):
    """Join compatible branch summaries to the source observation and legal actions."""
    outcomes = defaultdict(lambda: defaultdict(set))
    for branch in dataset.branches.values():
        if branch.split != split or branch.action is None:
            continue
        metadata = branch.raw
        horizon = metadata.get("horizon")
        continuation = metadata.get("continuation")
        sample = metadata.get("paired_sample")
        if horizon not in ("battle", "campaign") or not isinstance(continuation, str):
            continue
        if type(sample) is not int or sample < 0 or not continuation:
            continue
        group = (branch.root_episode_id, branch.root_decision_index, horizon, continuation, sample)
        outcomes[group][branch.action].add(branch.outcome)
    pairs_by_root = defaultdict(list)
    for (episode_id, index, *_), results in outcomes.items():
        winners = sorted(action for action, labels in results.items() if labels == {"win"})
        losers = sorted(action for action, labels in results.items() if labels == {"loss"})
        pairs_by_root[episode_id, index].extend((win, loss) for win in winners for loss in losers)
    return [BranchRoot(dataset.episodes[episode_id].decisions[index], tuple(pairs))
            for (episode_id, index), pairs in sorted(pairs_by_root.items()) if pairs]


def preference_step(model, roots, device):
    """Mean over pairs per root, then mean over roots per phase group."""
    obs = torch.as_tensor(np.stack([root.decision.obs for root in roots]), device=device)
    legal = np.zeros((len(roots), ACTION_COUNT), dtype=np.bool_)
    indices = []
    winners = []
    losers = []
    for i, root in enumerate(roots):
        legal[i, list(root.decision.legal)] = True
        for win, loss in root.pairs:
            indices.append(i)
            winners.append(win)
            losers.append(loss)
    logits = model(obs, torch.as_tensor(legal, device=device)).logits.float()
    indices = torch.tensor(indices, device=device)
    wins = torch.tensor(winners, device=device)
    losses = torch.tensor(losers, device=device)
    penalties = F.softplus(logits[indices, losses] - logits[indices, wins])
    counts = penalties.new_tensor([len(root.pairs) for root in roots])
    per_root = penalties.new_zeros(len(roots)).index_add(0, indices, penalties) / counts
    battle = torch.tensor([root.decision.phase == "battle" for root in roots], device=device)
    groups = [per_root[select].mean() for select in (battle, ~battle) if select.any()]
    return torch.stack(groups).mean()
