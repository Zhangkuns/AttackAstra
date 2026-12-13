"""Single-epoch inference entry point inside a disposable Colab T4 VM."""

import json
import os
from pathlib import Path
import sys
import time

import torch

from student_cpu_eval import check_summary, digest, opd, cohort_seeds


def main():
    os.environ.update(ASTRA_FAST_PRECISION='fp16', ASTRA_FAST_NO_COMPILE='1', ASTRA_DISABLE_FAST_GPU='0')
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_name(0)
    if 'T4' not in gpu.split():
        raise RuntimeError(f'expected T4, got {gpu}')
    if sys.argv[1:] == ['--check']:
        print(f'{gpu}: {len(cohort_seeds())} seeds; simulator {digest(Path(os.environ["ASTRALS_SIM_LIBRARY"]))}')
        return
    path = Path('inference.pt')
    saved = opd.load_checkpoint(path)
    policy = opd.checkpoint_model(saved).to('cuda:0').eval()
    identity = saved['identity']
    del saved
    decisions = 0
    last = None

    def progress(env, seeds, active, *unused):
        nonlocal decisions, last
        decisions += int(active.sum())
        now = time.monotonic()
        if last is None or now - last >= 30:
            print(f'{gpu}: {decisions} decisions, {torch.cuda.memory_allocated() // 2**20} MiB allocated', flush=True)
            last = now

    print(f'{gpu}: evaluating {identity}', flush=True)
    summary, rows = opd.evaluate_campaigns(policy, cohort_seeds(), mode='model', device='cuda:0',
                                          batch_size=512, workers=2, on_decision=progress)
    check_summary(summary)
    libraries = {Path(sys.executable).resolve(), Path(os.environ['ASTRALS_SIM_LIBRARY'])}
    for line in Path('/proc/self/maps').read_text().splitlines():
        file = Path(line.split()[-1])
        if file.name.startswith(('libtorch_', 'libcublas', 'libcuda.', 'libcudart.')) and file.is_file():
            libraries.add(file)
    summary.update(**identity, gpu=gpu, inference_sha256=digest(path),
                   binaries={p.name: digest(p) for p in sorted(libraries)})
    Path('result.json').write_text(json.dumps([summary, rows], allow_nan=False))


if __name__ == '__main__':
    main()
