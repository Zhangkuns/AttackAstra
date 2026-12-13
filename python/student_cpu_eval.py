"""Follow atomically published student checkpoints and evaluate each on CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

# Hide devices before importing torch, without changing other importers' settings.
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch

import train_legend_opd as opd
from legend_cohort import COHORT, EPISODES, cohort_seeds


def log(message):
    print(f'[{time.strftime("%H:%M:%S")} CPU eval] {message}', flush=True)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def wait_start(run):
    path = run / 'start.json'
    log(f'waiting for {path}')
    while True:
        done = (run / 'train.done').exists()
        try:
            start = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            if done:
                raise
            time.sleep(2)
            continue
        hashes = start.get('sha256') if isinstance(start, dict) else None
        if (isinstance(hashes, dict) and start.get('commit')
                and hashes.get('simulator') and hashes.get('selected_inventory')):
            return start
        if done:
            raise ValueError(f'{path}: missing commit, simulator or selected_inventory')
        time.sleep(2)


def select_simulator(expected):
    root = Path(__file__).resolve().parents[1]
    override = os.environ.get('ASTRALS_SIM_LIBRARY')
    candidates = [Path(override)] if override else [
        root / target / 'release/libastrals_sim.so'
        for target in ('.local/cargo-target-rollout-v2', 'target/dagger', 'target')]
    for path in candidates:
        if path.is_file() and digest(path) == expected:
            os.environ['ASTRALS_SIM_LIBRARY'] = str(path.resolve())
            return
    raise ValueError(f'set ASTRALS_SIM_LIBRARY to the simulator with sha256={expected}')


def check_summary(summary):
    if (summary['episodes'] != EPISODES or summary['greedy'] is not True
            or summary['search_expansions'] != 0 or summary['mode'] != 'model'
            or not 0 <= summary['wins'] <= EPISODES or summary['total_cleared'] < 0):
        raise ValueError('expected complete greedy model evaluation without search')


def checked_checkpoint(checkpoint, start, epoch):
    saved = opd.load_checkpoint(checkpoint)
    if (saved['training']['commit'] != start['commit']
            or saved['student_state']['contract']['inventory_sha256'] != start['sha256']['selected_inventory']
            or not saved['history'] or saved['history'][-1]['epoch'] != epoch):
        raise ValueError(f'{checkpoint}: checkpoint commit, inventory or epoch mismatch')
    return saved


def evaluate(checkpoint, start, epoch, args):
    saved = checked_checkpoint(checkpoint, start, epoch)
    policy = opd.checkpoint_model(saved).to('cpu').eval()
    del saved  # Release the optimizer snapshot before the long evaluation.
    seeds = cohort_seeds()
    last = time.monotonic()
    decisions = 0

    def progress(env, seed_buffer, active, *unused):
        nonlocal last, decisions
        decisions += int(active.sum())
        now = time.monotonic()
        if now - last >= 60:
            log(f'{checkpoint.stem}: {decisions} decisions so far')
            last = now

    summary, rows = opd.evaluate_campaigns(
        policy, seeds, mode='model', device='cpu', batch_size=args.batch_size,
        workers=args.workers, on_decision=progress)
    check_summary(summary)
    if len(seeds) != EPISODES or [row['seed'] for row in rows] != seeds:
        raise ValueError(f'{checkpoint}: incomplete or unordered {COHORT} rows')
    return summary, rows


def eval_epoch(checkpoint, epoch, start, args):
    out = checkpoint.with_suffix('')
    result = out / 'eval.json'
    rows_path = out / 'rows.jsonl'
    hashes = dict(start['sha256'], checkpoint=digest(checkpoint))
    identity = dict(commit=start['commit'], epoch=epoch, cohort=COHORT)
    if result.is_file():
        summary = json.loads(result.read_text())
        check_summary(summary)
        if (any(summary.get(k) != v for k, v in identity.items())
                or summary['sha256'] != dict(hashes, rows=digest(rows_path))):
            raise ValueError(f'{result}: cached evaluation provenance mismatch')
        log(f'{checkpoint.stem}: verified, skipping')
    else:
        log(f'{checkpoint.stem}: evaluating {EPISODES} campaigns')
        summary, rows = evaluate(checkpoint, start, epoch, args)
        out.mkdir(exist_ok=True)
        tmp = out / 'rows.jsonl.tmp'
        with tmp.open('w') as f:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f)
        tmp.replace(rows_path)
        hashes['rows'] = digest(rows_path)
        summary.update(**identity, sha256=hashes, device='cpu')
        # Publish the completion marker last. Orphaned rows are safe to redo.
        tmp = out / 'eval.json.tmp'
        tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        tmp.replace(result)
    return summary['wins'], summary['total_cleared']


def publish_best(run, checkpoint, report=log):
    best = run / 'best.pt'
    target = Path(os.path.relpath(checkpoint, run))
    if best.is_symlink() and best.readlink() == target:
        return
    tmp = run / '.best.pt.tmp'
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    tmp.replace(best)
    report(f'best.pt -> {target}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=32)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=512)
    args = parser.parse_args(argv)
    if min(args.threads, args.workers, args.batch_size) < 1:
        parser.error('threads, workers and batch size must be positive')
    torch.set_num_threads(args.threads)
    run = args.run
    start = wait_start(run)
    log(f'commit={start["commit"]} cohort={COHORT} threads={args.threads} workers={args.workers} '
        f'batch={args.batch_size}')
    follow(run, run, start, args, eval_epoch, log)


def follow(run, output, start, args, evaluate_epoch, report):
    best = None
    epoch = 1
    simulator_ready = False
    while True:
        checkpoint = run / f'epoch-{epoch:06d}.pt'
        # Read done first: the final checkpoint may arrive just before the marker.
        done = (run / 'train.done').exists()
        if not checkpoint.is_file():
            if done:
                if any(int(p.stem[6:]) > epoch for p in run.glob('epoch-??????.pt')
                       if p.stem[6:].isdigit()):
                    raise ValueError(f'training finished with missing {checkpoint}')
                report(f'queue drained: {epoch - 1} epochs')
                return
            report(f'waiting for {checkpoint.name}')
            while not (run / 'train.done').exists() and not checkpoint.is_file():
                time.sleep(2)
            continue
        if not simulator_ready:
            select_simulator(start['sha256']['simulator'])
            simulator_ready = True
        score = evaluate_epoch(checkpoint, epoch, start, args)
        report(f'{checkpoint.stem}: wins={score[0]} total_cleared={score[1]}')
        if best is None or score > best[0]:
            best = score, checkpoint
        epoch += 1
        # Reconstruct the whole cached prefix before replacing an existing best.
        if not (output / f'epoch-{epoch:06d}/eval.json').exists():
            publish_best(output, best[1], report)


if __name__ == '__main__':
    main()
