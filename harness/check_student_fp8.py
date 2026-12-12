"""Validate the experimental encoder precision on identical frozen student batches."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

import train_legend_opd as opd
from bench_student import digest, write, lt_calls, lt_metadata
from legend_cohort import COHORT


def read(path):
    return json.loads(path.read_text())


def capture(graph, arrays):
    # Keep the captured policy buffer alive for subsequent replays. The teacher
    # also calls masked_log_policy, but its inputs do not require gradients.
    original = opd.masked_log_policy

    def record(logits, legal):
        logp = original(logits, legal)
        if logits.requires_grad and torch.cuda.is_current_stream_capturing():
            graph.probe_policy = logp.detach()
        return logp

    with patch.object(opd, 'masked_log_policy', record):
        terms, norm = graph.run(arrays)
    encoder = graph.model.policy.backbone.encoder
    grads = [torch.cat([p.grad.flatten() for p in layer.parameters()]) for layer in encoder]
    if (len(grads) != 16 or not torch.isfinite(norm) or not torch.isfinite(terms['value_mse'])
            or not torch.isfinite(graph.probe_policy[graph.inputs[1]]).all()):
        raise FloatingPointError('non-finite policy/gradients or unexpected depth')
    return graph.probe_policy.cpu(), [g.cpu() for g in grads], norm.item(), terms['value_mse'].item() / len(graph.inputs[0])


def compare(reference, candidate, legal):
    choices = legal.sum(1) > 1
    ref, ref_grad, ref_norm, ref_mse = reference
    test, test_grad, test_norm, test_mse = candidate
    errors = torch.stack([(a - b).norm() / a.norm().clamp_min(1e-12)
                          for a, b in zip(ref_grad, test_grad, strict=True)])
    # Signed projection detects systematic attenuation/amplification hidden by L2.
    projections = torch.stack([torch.dot(a, b - a) / torch.dot(a, a).clamp_min(1e-24)
                               for a, b in zip(ref_grad, test_grad, strict=True)])
    kl = opd.reverse_kl(ref, test, legal)[choices]
    agree = (ref.argmax(1) == test.argmax(1))[choices]
    if (not len(kl) or not torch.isfinite(kl).all() or not torch.isfinite(errors).all()
            or not torch.isfinite(projections).all()):
        raise FloatingPointError('empty or nonfinite comparisons')
    return dict(choices=len(kl), agreement=agree.float().mean().item(), mean_kl=kl.mean().item(),
                bf16_grad_norm=ref_norm, fp8_grad_norm=test_norm, bf16_value_mse=ref_mse, fp8_value_mse=test_mse,
                layer_relative_l2=errors.tolist(), layer_projection_error=projections.tolist())


def main(exp):
    spec = read(exp / 'spec.json')
    cfg = spec['config']
    parent = exp.parent / spec['parent']
    parent_spec = read(parent / 'spec.json')
    wide = parent_spec['config'].get('student_width') == 1024
    source = Path(parent_spec['output']) if wide else parent
    evidence = read(source / 'eval.json')
    start = read(source / 'start.json')
    checkpoint = Path(parent_spec['output']) / 'student.pt'
    if (evidence['episodes'] != 10000 or not evidence['greedy'] or evidence['search_expansions']
            or evidence['cohort'] != COHORT or evidence['commit'] != start['commit']
            or evidence['plan'] != parent_spec['expected'] or evidence['first_battle_wins'] < 5000
            or digest(checkpoint) != evidence['sha256']['best']):
        raise SystemExit('require verified full BF16 epoch and independent 10k reload')
    modes = (True, 'mx', 'mx-sr', 'mx-dx', 'mx-dx-rows', 'mx-dx-gelu', 'mx-lt-tn', 'mx-lt', 'mx-lt-direct',
             'mx-lt-packed', 'mx-lt-dx-gelu')
    if os.environ['CUDA_VISIBLE_DEVICES'] != str(spec['physical_gpu']) or cfg['student_fp8'] not in modes:
        raise SystemExit('wrong GPU or disabled candidate')
    subprocess.run(['./harness/check_experiment.py', str(exp)], check=True)
    torch.set_num_threads(1)
    device = torch.device('cuda:0')
    budget = spec['gpu_memory_gib'] * 2**30
    if torch.cuda.get_device_capability() != (12, 0) or torch.cuda.mem_get_info()[0] < budget:
        raise SystemExit('requires an available SM120 GPU')
    torch.cuda.set_per_process_memory_fraction(budget / torch.cuda.get_device_properties(device).total_memory)
    torch.manual_seed(cfg['seed'])
    args = opd.parse_args(start['argv'] + ['--max-shards', '42', '--student-fp8'])
    registry = digest(args.preregistration)
    ready = opd.ShardQueue(args.train_from, False, registry_digest=registry).scan()
    plan, inventory = opd.student_plan([p for p, _ in ready], args)
    pilot = read(exp.parent / 'dagger-student-512x16-pilot-v1/spec.json')
    if inventory != pilot['sha256']['selected_inventory'] or registry != start['sha256']['registry']:
        raise SystemExit('pilot inventory changed')
    libs = Path(torch.__file__).parent / 'lib'
    packages = libs.parents[1]
    binaries = [libs / 'libtorch_cuda.so', libs / 'libtorch_cpu.so', packages / 'triton/_C/libtriton.so',
                packages / 'nvidia/cublas/lib/libcublas.so.12', packages / 'nvidia/cublas/lib/libcublasLt.so.12',
                packages / 'triton/backends/nvidia/bin/ptxas-blackwell', Path(shutil.which('nvidia-smi'))]
    hashes = {path.name: digest(path) for path in binaries}
    hashes.update(python=digest(sys.executable), simulator=digest(os.environ['ASTRALS_SIM_LIBRARY']))
    if any(start['sha256'][k] != v for k, v in hashes.items()):
        raise SystemExit('dependencies changed')
    hashes.update(checkpoint=evidence['sha256']['best'], inventory=inventory, registry=registry)
    lt = lt_metadata(hashes) if str(cfg['student_fp8']).startswith('mx-lt') else {}
    if wide and (args.student_width != 1024 or parent_spec['config'].get('student_fp8')
                 or start['commit'] != opd.git_commit() or start['sha256']['libcublasLt.so.13'] != hashes['libcublasLt.so.13']):
        raise SystemExit('expected same-build wide BF16 checkpoint')
    out = Path(spec['output'])
    out.mkdir(exist_ok=False)
    metadata = dict(commit=opd.git_commit(), parent_commit=start['commit'], sha256=hashes, config=cfg,
                    gpu=spec['physical_gpu'], torch=torch.__version__, limits=spec['limits'], **lt)
    write(out / 'start.json', metadata)
    saved = opd.load_checkpoint(checkpoint)
    model = opd.PPOPolicy(opd.checkpoint_model(saved), dual_critic=True,
                          battle_critic_state=saved['ppo_battle_critic'],
                          outside_critic_state=saved['ppo_outside_critic']).to(device).eval()
    if wide:
        metadata['parameters'] = sum(p.numel() for p in model.parameters())
        if metadata['parameters'] != 236182714:
            raise RuntimeError('wrong frozen architecture')
        del saved
    data = opd.load_student_group(plan[0].paths)
    anchor = ~data.searched & (data.legal.sum(1) > 1)
    order = np.random.default_rng([cfg['seed'], 1, 0, 1]).permutation(len(data.obs))
    rows, references = [], []
    with (out / 'metrics.jsonl').open('x') as f:
        for fp8 in (False, cfg['student_fp8']):
            args.student_fp8 = fp8
            graph = opd.StudentGraph(model, args)
            for i in range(cfg['batches']):
                idx = order[i * args.minibatch:(i + 1) * args.minibatch]
                arrays = graph.prepare(data, idx, anchor)
                if arrays is None:
                    raise RuntimeError('ineligible probe batch')
                try:
                    sample = capture(graph, arrays)
                    if not fp8:
                        references.append(sample)
                        continue
                    result = compare(references[i], sample, torch.from_numpy(arrays[1]))
                except FloatingPointError as exc:
                    print(json.dumps(dict(batch=i, fp8=fp8, error=str(exc))), file=f)
                    write(out / 'eval.json', dict(metadata, numerics_ok=0, failed_batch=i, fp8=fp8, error=str(exc)))
                    return
                rows.append(result)
                print(json.dumps(dict(batch=i, **result), allow_nan=False), file=f, flush=True)
            model.zero_grad(set_to_none=True)
            del graph
            torch.cuda.empty_cache()
    if lt:
        metadata.update(lt_api_calls=lt_calls(cfg['student_fp8']))
    observed = dict(max_mean_kl=max(r['mean_kl'] for r in rows), min_agreement=min(r['agreement'] for r in rows),
                    max_layer_relative_l2=max(max(r['layer_relative_l2']) for r in rows),
                    mean_layer_projection_error=np.mean([r['layer_projection_error'] for r in rows], axis=0).tolist(),
                    mean_value_mse_delta=float(np.mean([r['fp8_value_mse'] - r['bf16_value_mse'] for r in rows])))
    limits = spec['limits']
    passed = (observed['max_mean_kl'] <= limits['max_mean_kl'] and observed['min_agreement'] >= limits['min_agreement']
              and observed['max_layer_relative_l2'] <= limits['max_layer_relative_l2'])
    write(out / 'eval.json', dict(metadata, **observed, numerics_ok=int(passed),
                                  rows=len(rows) * args.minibatch, choices=sum(r['choices'] for r in rows)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
