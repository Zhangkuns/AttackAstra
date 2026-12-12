"""CPU PPO for Astrals, including fully unlocked Legend. No future seed/RNG input enters the policy."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from astrals import ACTION_COUNT, ACTION_COUNTS, Batch, LEGEND_BATTLE_OBS, OBS_SIZE, SCENARIOS
from legend_cohort import COHORT, EPISODES, SEED_BASE, cohort_seeds, valid_eval_count

BOARD = Path(__file__).resolve().parents[1] / "data/simple-arena.json"


class BattlePolicy(nn.Module):
    """Actor/destination scoring with shared unit features and a separate value head."""

    def __init__(self, width=64, *, scenario="simple-arena", architecture="mlp"):
        super().__init__()
        self.scenario = scenario
        self.camp = scenario == "camp-arena"
        self.fire_waves = scenario != "simple-arena"
        self.architecture = architecture
        tiles = json.loads(BOARD.read_text())["tiles"]
        assert 1 + 3 * len(tiles) == ACTION_COUNT
        self.register_buffer("tiles", torch.tensor([t["pos"] for t in tiles]).float() / 5)
        self.register_buffer("jobs", torch.eye(4))
        self.register_buffer("unit_scale", torch.tensor([5, 5, 16, 1]))
        self.register_buffer("global_scale", torch.tensor([32, 2, 64, 32]))
        self.unit = nn.Sequential(nn.Linear(8, width), nn.SiLU())
        if self.fire_waves:
            self.wisp = nn.Sequential(nn.Linear(4, width), nn.SiLU())
        if architecture == "attention":
            self.context = nn.Linear(4, width)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True,
                                           norm_first=True, activation="gelu"),
                2, norm=nn.LayerNorm(width), enable_nested_tensor=False,
            )
        elif architecture == "mlp":
            self.shared = nn.Sequential(nn.Linear((4 + int(self.fire_waves)) * width + 4, width), nn.SiLU(),
                                        nn.Linear(width, width), nn.SiLU())
        else:
            raise ValueError(f"unknown architecture: {architecture}")
        self.tile = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.query = nn.Linear(width * 2, width)
        self.end = nn.Linear(width, 1)
        self.value = nn.Linear(width, 1)
        if self.camp:
            self.run_context = nn.Sequential(nn.Linear(10, width), nn.SiLU(), nn.Linear(width, width))
            self.run_jobs = nn.Embedding(4, 4)
            self.camp_head = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 3))
        self.inv_scale = width ** -0.5

    def forward(self, obs, legal):
        units = obs[:, 4:OBS_SIZE].reshape(-1, 4, 4) / self.unit_scale
        u = self.unit(torch.cat((units, self.jobs.expand(len(obs), -1, -1)), dim=-1))
        globals_ = obs[:, :4] / self.global_scale
        inputs = [globals_, u.flatten(1)]
        enc = [u]
        if self.fire_waves:
            wisps = obs[:, OBS_SIZE:24].reshape(-1, 2, 2)
            alive = (wisps[..., 1:] > 0).float()
            coords = self.tiles[wisps[..., 0].long().clamp_min(0)] * alive
            encoded = self.wisp(torch.cat((coords, wisps[..., 1:] / 2, alive), dim=-1))
            inputs.append((encoded * alive).sum(dim=1))
            enc.append(encoded * alive)
        if self.architecture == "attention":
            enc.insert(0, self.context(globals_)[:, None])
            padding = None
            if self.fire_waves:
                padding = torch.cat((torch.zeros_like(obs[:, :5], dtype=torch.bool), ~alive.squeeze(-1).bool()), dim=1)
            contextual = self.encoder(torch.cat(enc, dim=1), src_key_padding_mask=padding)
            g, u = contextual[:, 0], contextual[:, 1:5]
        else:
            g = self.shared(torch.cat(inputs, dim=-1))
        if self.camp:
            phase, xp, level, equipped, next_fire = obs[:, 24:].unbind(1)
            stage = torch.nn.functional.one_hot(phase.long(), 4).float()
            run = self.run_context(torch.cat((stage, (xp / 150)[:, None], (level / 3)[:, None],
                                              self.run_jobs(equipped.long())), dim=1))
            # Next encounter is public; use it directly in the upgrade head, not as
            # a proxy for battle RNG. The battle head sees the equipped upgrade.
            g = g + run
        q = self.query(torch.cat((u[:, :3], g[:, None].expand(-1, 3, -1)), dim=-1))
        candidates = q @ self.tile(self.tiles).T * self.inv_scale
        logits = torch.cat((self.end(g), candidates.flatten(1)), dim=-1)
        if self.camp:
            future = run * (next_fire[:, None].float() * 2 - 1)
            logits = torch.cat((logits, self.camp_head(torch.cat((g, future), dim=1))), dim=1)
        return logits.masked_fill(~legal, -torch.inf), self.value(g).squeeze(-1)


def make_policy(scenario, architecture):
    if scenario == "legend-full":
        from legend_policy import LegendPolicy
        return LegendPolicy(architecture=architecture)
    return BattlePolicy(scenario=scenario, architecture=architecture)


class CampaignPolicy(nn.Module):
    """Expose legacy LegendPolicy's tuple output to the random-roster evaluator."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, obs, legal):
        # Legacy checkpoints lack rows for current job 47 and map 50.
        obs = obs.clone()
        jobs = obs[:, 8 + 3:LEGEND_BATTLE_OBS:7]
        jobs.masked_fill_(jobs == self.model.job_id.num_embeddings, 0)
        maps = obs[:, 3]
        maps.masked_fill_(maps + 1 == self.model.map_id.num_embeddings, -1)
        logits, _ = self.model(obs, legal)
        return {"logits": logits}


def evaluation_range(scenario, episodes, seed):
    if scenario != 'legend-full':
        return (512 if episodes is None else episodes, 1 << 40 if seed is None else seed)
    count = EPISODES if episodes is None else episodes
    if not valid_eval_count(count) or seed not in (None, SEED_BASE):
        raise ValueError(f'Legend requires {COHORT} or a 1-255 episode smoke prefix')
    return count, SEED_BASE


def evaluate_legend(model, episodes, workers):
    from eval_legend_model import evaluate_campaigns
    scores, _ = evaluate_campaigns(CampaignPolicy(model), cohort_seeds()[:episodes], workers=workers)
    smoke = episodes != EPISODES
    scores.update(cohort=None if smoke else COHORT, seed_base=SEED_BASE, smoke=smoke,
                  scenario="legend-full-random", policy="greedy")
    return scores


def encounters_won(obs):
    return obs[:, 1] * 3 + obs[:, 2] + np.isin(obs[:, 0], (1, 2))


def gae(rewards, vals, next_vals, terminated, truncated, gamma, lam):
    adv = np.empty_like(vals)
    tail = 0.0
    for t in reversed(range(len(vals))):
        delta = rewards[t] + gamma * (~terminated[t]) * next_vals[t] - vals[t]
        continuation = ~(terminated[t] | truncated[t])
        tail = delta + gamma * lam * continuation * tail
        adv[t] = tail
    return adv


def tensors(obs, mask):
    # Batch views are borrowed; copy or load into owned storage before mutating Batch.
    return torch.tensor(obs), torch.tensor(mask)


@torch.no_grad()
def evaluate(model, count, start_seed, policy, win_flags=None, max_episode_steps=1024):
    rng = np.random.default_rng(50128)
    wins = losses = timeouts = steps = 0
    camp_counts = np.zeros(3, dtype=np.int64)
    legend = model.scenario == "legend-full"
    cleared = np.zeros(13, dtype=np.int64)
    for start in range(0, count, 128):
        n = min(128, count - start)
        seeds = np.arange(n, dtype=np.uint64) + np.uint64(start_seed + start)
        won = np.zeros(n, dtype=bool)
        with Batch(seeds, scenario=model.scenario) as env:
            obs, mask = env.observe()
            for _ in range(max_episode_steps if legend else 2**31):
                active = mask.any(1)
                if not active.any():
                    break
                actions = np.full(n, -1, dtype=np.int32)
                if policy == "random":
                    actions[active] = (rng.random(mask[active].shape) * mask[active]).argmax(1)
                else:
                    logits, _ = model(*tensors(obs[active], mask[active]))
                    if policy == "sampled":
                        actions[active] = Categorical(logits=logits).sample().numpy()
                    else:
                        actions[active] = logits.argmax(1).numpy()
                    if policy in {"random-camp", "acolyte-camp"}:
                        draft = mask[:, ACTION_COUNT:].any(1)
                        offers = mask[draft, ACTION_COUNT:]
                        ranking = rng.random(offers.shape) if policy == "random-camp" else [3, 2, 1]
                        actions[draft] = ACTION_COUNT + (ranking * offers).argmax(1)
                if model.camp:
                    chosen = actions[actions >= ACTION_COUNT] - ACTION_COUNT
                    camp_counts += np.bincount(chosen, minlength=3)
                obs, mask, result = env.step(actions)
                if np.any(result[active, 3] != 0):
                    raise RuntimeError("eval policy generated an illegal action")
                wins += int((result[:, 0] == 1).sum())
                won |= result[:, 0] == 1
                losses += int((result[:, 0] == -1).sum())
                timeouts += int(result[:, 2].sum())
                steps += int(active.sum())
            if legend:
                timeouts += int(mask.any(1).sum())
                cleared += np.bincount(encounters_won(obs), minlength=13)
        if win_flags is not None:
            win_flags[start:start + n] = won
    assert wins + losses + timeouts == count
    score = dict(scenario=model.scenario, policy=policy, episodes=count, wins=wins, losses=losses, truncated=timeouts,
                 win_rate=wins / count, steps=steps)
    if model.camp:
        score["draft_picks"] = dict(zip(("pathos", "last_rites", "axe_boomerang"), camp_counts.tolist()))
    if legend:
        score["cleared_encounters_histogram"] = cleared.tolist()
        score["max_episode_steps"] = max_episode_steps
    return score


def legend_training_ranges(checkpoint):
    ranges = checkpoint.get("train_seed_ranges")
    if ranges is None:
        ranges = [checkpoint["train_seed_range"]]
    if any(not 0 <= lo < hi <= 2**64 for lo, hi in ranges):
        raise ValueError("invalid checkpoint training seed range")
    return ranges


def require_disjoint_eval(ranges, eval_start, count):
    if any(eval_start < hi and lo < eval_start + count for lo, hi in ranges):
        raise ValueError("train and evaluation seed ranges must not overlap")


def initialize_policy(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = ("astrals-ppo-v1", model.scenario, model.architecture,
                SCENARIOS[model.scenario], ACTION_COUNTS[model.scenario])
    actual = tuple(checkpoint.get(key) for key in
                   ("format", "scenario", "architecture", "observation_size", "action_count"))
    if actual != expected:
        raise ValueError("initialization checkpoint scenario, architecture, or layout is incompatible")
    # Copy the shared encoder and policy weights. The critic and optimizer
    # start fresh because the new rollouts can have a different reward target.
    state = dict(checkpoint["model"])
    state.update({f"value.{key}": value for key, value in model.value.state_dict().items()})
    model.load_state_dict(state)
    return legend_training_ranges(checkpoint)


def train(args):
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    model = make_policy(args.scenario, args.architecture)
    legend = args.scenario == "legend-full"
    inherited_ranges = initialize_policy(model, args.init_from) if args.init_from else []
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    n, t = args.slots, args.horizon
    shape = (t, n)
    obs_size = SCENARIOS[args.scenario]
    action_count = ACTION_COUNTS[args.scenario]
    obs_buf = np.empty((*shape, obs_size), np.int16)
    mask_buf = np.empty((*shape, action_count), bool)
    actions = np.empty(shape, np.int64)
    logp, vals, next_vals, rewards = (np.empty(shape, np.float32) for _ in range(4))
    terminated, truncated = (np.empty(shape, bool) for _ in range(2))
    args.eval_episodes, eval_start = evaluation_range(args.scenario, args.eval_episodes, args.eval_seed)
    train_start = args.seed * 10_000_000
    # Each slot advances by n at most once per decision.
    train_limit = train_start + n * (1 + t * args.updates)
    if train_limit > 2**64:
        raise ValueError("training seed range must fit u64")
    require_disjoint_eval([*inherited_ranges, [train_start, train_limit]], eval_start,
                          EPISODES if legend else args.eval_episodes)
    seeds = np.arange(n, dtype=np.uint64) + train_start
    episode_steps = np.zeros(n, dtype=np.int64)
    initial_policy = "greedy" if args.init_from else "random"
    initial = (evaluate_legend(model, args.eval_episodes, args.workers) if legend else
               evaluate(model, args.eval_episodes, eval_start, initial_policy, max_episode_steps=args.max_episode_steps))
    print(json.dumps(dict(initial, stage="before_training")), flush=True)
    start = perf_counter()
    with Batch(seeds, workers=args.workers, scenario=args.scenario) as env:
        obs, mask = env.observe()
        for update in range(1, args.updates + 1):
            wins = losses = timeouts = 0
            with torch.no_grad():
                for i in range(t):
                    obs_buf[i], mask_buf[i] = obs, mask
                    logits, v = model(torch.from_numpy(obs_buf[i]), torch.from_numpy(mask_buf[i]))
                    dist = Categorical(logits=logits)
                    action = dist.sample()
                    actions[i], logp[i], vals[i] = action.numpy(), dist.log_prob(action).numpy(), v.numpy()
                    obs, mask, result = env.step(actions[i].astype(np.int32))
                    if result[:, 3].any():
                        raise RuntimeError("train policy generated an illegal action")
                    rewards[i], terminated[i], truncated[i] = result[:, 0], result[:, 1], result[:, 2]
                    if legend:
                        episode_steps += 1
                        truncated[i] |= (episode_steps >= args.max_episode_steps) & ~terminated[i]
                        if args.encounter_reward:
                            cleared = encounters_won(obs) - encounters_won(obs_buf[i])
                            rewards[i] += args.encounter_reward * cleared
                    next_vals[i].fill(0)
                    # With no reset, the next observation becomes the next policy input.
                    if i:
                        keep = ~(terminated[i - 1] | truncated[i - 1])
                        next_vals[i - 1, keep] = vals[i, keep]
                    bootstrap = ~terminated[i] if i == t - 1 else truncated[i]
                    if bootstrap.any():
                        next_obs, next_mask = tensors(obs[bootstrap], mask[bootstrap])
                        if model.camp:
                            # Finished is an interface marker. On a time limit the
                            # continuation value still belongs to the same battle.
                            cut = torch.from_numpy(truncated[i, bootstrap])
                            next_obs[cut, 24] = torch.from_numpy(obs_buf[i, bootstrap, 24])[cut]
                        _, v_after = model(next_obs, next_mask)
                        next_vals[i, bootstrap] = v_after.numpy()
                    done = terminated[i] | truncated[i]
                    if done.any():
                        wins += int((result[:, 0] == 1).sum())
                        losses += int((result[:, 0] == -1).sum())
                        episode_steps[done] = 0
                        timeouts += int(truncated[i].sum())
                        seeds += done.astype(np.uint64) * n
                        obs, mask = env.reset(seeds, where=done)
            adv = torch.from_numpy(gae(rewards, vals, next_vals, terminated, truncated, 0.997 if legend else 0.99, 0.95))
            target = adv + torch.from_numpy(vals)
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            x, m = torch.from_numpy(obs_buf.reshape(-1, obs_size)), torch.from_numpy(mask_buf.reshape(-1, action_count))
            a, old = torch.from_numpy(actions.ravel()), torch.from_numpy(logp.ravel())
            adv, target = adv.flatten(), target.flatten()
            for _ in range(3):
                for j in torch.randperm(n * t).split(args.minibatch):
                    logits, v = model(x[j], m[j])
                    dist = Categorical(logits=logits)
                    ratio = (dist.log_prob(a[j]) - old[j]).exp()
                    pg = -torch.minimum(ratio * adv[j], ratio.clamp(0.8, 1.2) * adv[j]).mean()
                    vf = (v - target[j]).square().mean()
                    loss = pg + 0.5 * vf - 0.01 * dist.entropy().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
                    opt.step()
            if update == 1 or update % 10 == 0 or update == args.updates:
                print(json.dumps(dict(update=update, transitions=update * n * t, wins=wins,
                                      losses=losses, truncated=timeouts, loss=float(loss.detach()),
                                      wall_seconds=perf_counter() - start)), flush=True)
    if legend:
        print(json.dumps(evaluate_legend(model, args.eval_episodes, args.workers)), flush=True)
    else:
        for policy in ("greedy", "sampled", "random-camp") if model.camp else ("greedy", "sampled"):
            torch.manual_seed(420051)
            print(json.dumps(evaluate(model, args.eval_episodes, eval_start, policy,
                                      max_episode_steps=args.max_episode_steps)), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format="astrals-ppo-v1", scenario=args.scenario, model=model.state_dict(),
                    architecture=args.architecture, train_seed=args.seed,
                    transitions=args.updates * n * t, observation_size=obs_size,
                    action_count=action_count, encounter_reward=args.encounter_reward,
                    max_episode_steps=args.max_episode_steps, training_method="ppo",
                    train_seed_range=[train_start, int(seeds.max()) + 1],
                    train_seed_ranges=[*inherited_ranges, [train_start, int(seeds.max()) + 1]],
                    initialized_from=str(args.init_from) if args.init_from else None), args.out)


def evaluate_checkpoint(path, episodes, eval_seed, threads, max_episode_steps):
    torch.set_num_threads(threads)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] == "astrals-simple-arena-ppo-v1":
        checkpoint = dict(checkpoint, scenario="simple-arena")
    elif checkpoint["format"] != "astrals-ppo-v1":
        raise ValueError("incompatible checkpoint")
    scenario = checkpoint["scenario"]
    episodes, eval_seed = evaluation_range(scenario, episodes, eval_seed)
    if scenario == "legend-full":
        if (checkpoint["observation_size"], checkpoint["action_count"]) != (
            SCENARIOS[scenario], ACTION_COUNTS[scenario],
        ):
            raise ValueError("incompatible Legend observation or action layout")
        require_disjoint_eval(legend_training_ranges(checkpoint), eval_seed, EPISODES)
    model = make_policy(scenario, checkpoint.get("architecture", "mlp"))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if scenario == 'legend-full':
        print(json.dumps(dict(evaluate_legend(model, episodes, threads), architecture=model.architecture,
                              train_seed=checkpoint.get('train_seed'))), flush=True)
        return
    policies = ("random", "greedy", "sampled", "random-camp", "acolyte-camp") if model.camp else ("random", "greedy", "sampled")
    paired = {}
    for policy in policies:
        torch.manual_seed(420051)
        flags = None
        if model.camp and policy in {"greedy", "random-camp", "acolyte-camp"}:
            flags = paired[policy] = np.zeros(episodes, dtype=bool)
        scores = evaluate(model, episodes, eval_seed, policy, flags, max_episode_steps)
        print(json.dumps(dict(scores, eval_seed=eval_seed, architecture=model.architecture,
                              train_seed=checkpoint.get("train_seed"))), flush=True)
    if model.camp:
        learned = paired["greedy"]
        for baseline in ("random-camp", "acolyte-camp"):
            other = paired[baseline]
            print(json.dumps(dict(eval_seed=eval_seed, episodes=episodes, train_seed=checkpoint.get("train_seed"),
                                  baseline=baseline, both_win=int((learned & other).sum()),
                                  both_fail=int((~learned & ~other).sum()), learned_only=int((learned & ~other).sum()),
                                  baseline_only=int((~learned & other).sum()))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--eval-episodes", type=int, help="default: 10000 for Legend; 512 otherwise")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--scenario", choices=("simple-arena", "fire-waves", "camp-arena", "legend-full"),
                   default="simple-arena")
    p.add_argument("--architecture", choices=("mlp", "attention", "entity"), default="mlp")
    checkpoints = p.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint", type=Path, help="evaluate a saved model instead of training")
    checkpoints.add_argument("--init-from", type=Path, help="initialize Legend PPO policy weights from a checkpoint")
    p.add_argument("--eval-seed", type=int, help="custom evaluation start for non-Legend scenarios")
    p.add_argument("--out", type=Path)
    p.add_argument("--max-episode-steps", type=int, default=1024,
                   help="Legend decision cap, with capped runs counted as timeouts")
    p.add_argument("--encounter-reward", type=float, default=0.0,
                   help="optional Legend training-only reward per cleared encounter")
    args = p.parse_args()
    count, start = evaluation_range('arena', args.eval_episodes, args.eval_seed)
    if min(args.slots, args.workers, args.torch_threads, args.horizon,
           args.updates, args.minibatch, count, args.max_episode_steps) < 1 or not 0 <= args.seed < 100_000:
        p.error("counts must be positive and seed must be in [0,100000)")
    if not 0 <= start <= 2**64 - count:
        p.error("evaluation seed range must fit u64")
    if not 0 <= args.encounter_reward <= 1 or (args.encounter_reward and args.scenario != "legend-full"):
        p.error("encounter reward must be in [0, 1] and is available for Legend only")
    if args.architecture == "entity" and not args.checkpoint and args.scenario != "legend-full":
        p.error("--architecture entity requires --scenario legend-full")
    if args.init_from and args.scenario != "legend-full":
        p.error("--init-from requires --scenario legend-full")
    if args.checkpoint:
        evaluate_checkpoint(args.checkpoint, args.eval_episodes, args.eval_seed, args.torch_threads,
                            args.max_episode_steps)
    else:
        if args.out is None:
            suffix = "" if args.architecture == "mlp" else f"-{args.architecture}"
            args.out = Path(f".local/models/{args.scenario}-ppo{suffix}.pt")
        if args.init_from and args.init_from.resolve() == args.out.resolve():
            p.error("--out must differ from --init-from")
        train(args)
