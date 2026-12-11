#!/usr/bin/env bash
# Run the resident GPU 1 trainer and collectors in the foreground. CPU collectors can
# attach in a second invocation. --stop requests graceful completion of active shards.
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
shared="/home/zks/Disk/AIAgent/AttackAstra"
python="$shared/.venv/bin/python"
lib="$shared/target/release/libastrals_sim.so"
init="$shared/.local/offline-training/p7-p2-ablation/p2-struct-anneal-100m/best.pt"
out=".local/offline-training/p7-p2-ablation/dagger-gpu1-loop-v1"
mode=gpu
mode_set=0
ng=3
nc=0
cpu_threads=4
cpu_workers=4
max_shards=0
stagger=10
distill_loss=reverse_kl
minibatch=256
microbatch=256
replay_window=0
dagger_beta=0.5
stop=0

usage() {
    cat <<'HELP'
Usage: harness/run_gpu1_loop.sh [--mode gpu|cpu|all] [--out DIR]
    [--gpu-collectors 3] [--cpu-collectors 0] [--cpu-torch-threads 4]
    [--cpu-workers 4] [--max-shards 0] [--stagger-s 10] [--stop]
    [--distill-loss reverse_kl|forward_kl] [--minibatch 256] [--microbatch 256]
    [--replay-window 0] [--dagger-beta 0.5]

GPU and all modes require a fresh output directory. CPU mode attaches to that run
and needs a positive --cpu-collectors count. --max-shards bounds the trainer. A
bounded launcher lets each of its collectors complete a shard with published weights
before stopping them. --stop stops both groups unless --mode narrows the selection.
HELP
}
fail() { printf '%s\n' "$*" >&2; exit 1; }
while (($#)); do
    case $1 in
        --help|-h) usage; exit 0 ;;
        --stop) stop=1; shift; continue ;;
        --mode|--out|--gpu-collectors|--cpu-collectors|--cpu-torch-threads|--cpu-workers|--max-shards|--stagger-s|--distill-loss|--minibatch|--microbatch|--replay-window|--dagger-beta)
            (($# >= 2)) || fail "$1 needs a value" ;;
        *) fail "unknown option: $1" ;;
    esac
    case $1 in
        --mode) mode=$2; mode_set=1 ;;
        --out) out=$2 ;;
        --gpu-collectors) ng=$2 ;;
        --cpu-collectors) nc=$2 ;;
        --cpu-torch-threads) cpu_threads=$2 ;;
        --cpu-workers) cpu_workers=$2 ;;
        --max-shards) max_shards=$2 ;;
        --stagger-s) stagger=$2 ;;
        --distill-loss) distill_loss=$2 ;;
        --minibatch) minibatch=$2 ;;
        --microbatch) microbatch=$2 ;;
        --replay-window) replay_window=$2 ;;
        --dagger-beta) dagger_beta=$2 ;;
    esac
    shift 2
done
[[ $mode == gpu || $mode == cpu || $mode == all ]] || fail "--mode must be gpu, cpu, or all"
[[ $distill_loss == reverse_kl || $distill_loss == forward_kl ]] || fail "--distill-loss must be reverse_kl or forward_kl"
for value in "$ng" "$nc" "$cpu_threads" "$cpu_workers" "$max_shards" "$stagger" "$minibatch" "$microbatch" "$replay_window"; do
    [[ $value =~ ^(0|[1-9][0-9]{0,8})$ ]] || fail "expected a nonnegative integer, got $value"
done
((minibatch > 0 && microbatch > 0)) || fail "--minibatch and --microbatch must be positive"
/usr/bin/python3 - "$dagger_beta" <<'PY' || fail "--dagger-beta must be a finite number in [0, 1]"
import sys

try:
    beta = float(sys.argv[1])
except ValueError:
    sys.exit(1)
sys.exit(not 0 <= beta <= 1)
PY
[[ -n $out ]] || fail "--out must be nonempty"
if [[ $out != /* ]]; then out="$repo/$out"; fi
out=$(realpath -m -- "$out")
logs="$out/logs"
meta="$out/pids"
trainer="$repo/python/train_legend_opd.py"
[[ -x $python ]] || fail "missing Python interpreter: $python"

signal_children() {
    # pidfd holds the process identity across checks and delivery, including PID reuse.
    /usr/bin/python3 - "$trainer" "$@" <<'PY'
import os
from pathlib import Path
import signal
import sys
import time

entrypoint, *directories = sys.argv[1:]
for directory in map(Path, directories):
    for record in directory.glob("*.pid"):
        try:
            pid_text, start, token = record.read_text().strip().split("\t")
            pid = int(pid_text)
            if pid <= 1:
                continue
            fd = os.pidfd_open(pid)
        except (FileNotFoundError, ProcessLookupError, ValueError):
            continue
        try:
            process = Path(f"/proc/{pid}")
            # A just-forked child may still be starting env/taskset. Validate the
            # final Python process before signaling, even if --stop landed early.
            for attempt in range(20):
                stat = (process / "stat").read_text().rsplit(") ", 1)[1].split()
                if stat[19] != start or stat[0] == "Z":
                    break
                cmdline = (process / "cmdline").read_bytes().split(b"\0")
                if os.fsencode(entrypoint) in cmdline:
                    environ = (process / "environ").read_bytes().split(b"\0")
                    if os.fsencode(f"ASTRA_LOOP_TOKEN={token}") in environ:
                        signal.pidfd_send_signal(fd, signal.SIGTERM)
                        break
                time.sleep(0.05)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        finally:
            os.close(fd)
PY
}

if ((stop)); then
    [[ -d $meta ]] || fail "no PID metadata for $out"
    if ((!mode_set)); then mode=all; fi
    stop_groups=()
    if [[ $mode != cpu && -d $meta/gpu ]]; then stop_groups+=("$meta/gpu"); fi
    if [[ $mode != gpu && -d $meta/cpu ]]; then stop_groups+=("$meta/cpu"); fi
    for group in "${stop_groups[@]}"; do touch -- "$group/stop"; done
    signal_children "${stop_groups[@]}"
    exit 0
fi

[[ -r $init && -s $init ]] || fail "missing initial checkpoint: $init"
[[ -r $lib && -s $lib ]] || fail "missing simulator library: $lib"
printf 'Simulator SHA-256: '
sha256sum -- "$lib"

if [[ $mode != cpu ]]; then
    ((ng > 0)) || fail "GPU mode needs at least one GPU collector"
    [[ ! -e $out ]] || fail "use a fresh output directory: $out"
    gpu_uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader,nounits)
    [[ $gpu_uuid == GPU-* ]] || fail "nvidia-smi could not identify physical GPU 1"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$python" - "$gpu_uuid" <<'PY'
import sys
import torch

if torch.cuda.device_count() != 1:
    raise SystemExit("expected exactly one visible CUDA device")
device = torch.cuda.get_device_properties(0)
if str(device.uuid).removeprefix("GPU-").lower() != sys.argv[1].removeprefix("GPU-").lower():
    raise SystemExit(f"CUDA device does not match physical GPU 1 ({sys.argv[1]}): {device}")
print(f"Physical GPU 1 -> cuda:0 ({device.name}, {device.uuid})", flush=True)
PY
fi
if [[ $mode == cpu ]]; then
    ((nc > 0)) || fail "CPU mode needs at least one CPU collector"
    [[ -d $meta/gpu ]] || fail "CPU mode needs an existing GPU loop directory: $out"
    if flock -n "$meta/gpu/control.lock" true; then fail "GPU supervisor is not running: $out"; fi
fi
if [[ $mode == gpu && $nc != 0 ]]; then fail "use --mode all or cpu with --cpu-collectors"; fi
if [[ $mode == cpu && $max_shards != 0 ]]; then fail "--max-shards applies to the GPU trainer"; fi

cpu_sets=()
if ((nc > 0)); then
    ((cpu_threads > 0 && cpu_workers > 0)) || fail "CPU thread and worker counts must be positive"
    # Live and scratch each have at least one simulator worker. Enforce the place
    # budget with disjoint inherited affinity, including extra library threads.
    places=$((cpu_threads + (cpu_workers > 1 ? cpu_workers : 2)))
    ((nc <= 32 / places)) || fail "CPU collectors require more than 32 logical CPU places"
    assignment=$("$python" - "$nc" "$places" <<'PY'
import os
import sys

collectors, width = map(int, sys.argv[1:])
cpus = sorted(os.sched_getaffinity(0))
if len(cpus) < collectors * width:
    raise SystemExit("insufficient logical CPUs in launcher affinity")
for i in range(collectors):
    print(",".join(map(str, cpus[i * width:(i + 1) * width])))
PY
    )
    mapfile -t cpu_sets <<< "$assignment"
fi

if [[ $mode != cpu ]]; then
    mkdir -p -- "$(dirname -- "$out")"
    mkdir -- "$out"          # Atomic fresh-directory check for concurrent invocations.
fi
mkdir -p -- "$logs" "$out/shards"
owned=()
claim_group() {
    local group=$1 fd=$2 path="$meta/$1"
    mkdir -p -- "$path"
    if [[ $fd == 8 ]]; then exec 8>"$path/control.lock"; else exec 9>"$path/control.lock"; fi
    flock -n "$fd" || fail "$group supervisor already running for $out"
    # A stale supervisor must be stopped explicitly before logs can be reused.
    if compgen -G "$path/*.pid" >/dev/null; then
        fail "stale $group PID records in $path; inspect them and run --stop before removing them"
    fi
    rm -f -- "$path/stop"
    owned+=("$path")
}

pids=()
collector_tags=()
collector_pids=()
cleanup() {
    local status=$?
    trap - EXIT
    trap '' INT TERM
    if ((${#pids[@]})); then
        signal_children "${owned[@]}" || status=1
        local pid
        for pid in "${pids[@]}"; do wait "$pid" || :; done
    fi
    local group
    for group in "${owned[@]}"; do rm -f -- "$group/"*.pid; done
    exit "$status"
}
trap cleanup EXIT
requested_exit=0
trap 'requested_exit=130' INT
trap 'requested_exit=143' TERM
if [[ $mode != cpu ]]; then claim_group gpu 8; fi
if ((nc > 0)); then claim_group cpu 9; fi
read -r token < /proc/sys/kernel/random/uuid

stopping() {
    if ((requested_exit)); then return 0; fi
    local group
    for group in "${owned[@]}"; do
        if [[ -e $group/stop ]]; then return 0; fi
    done
    return 1
}

spawn() {
    local group=$1 tag=$2 visible=$3 cpu_set=$4 pid start
    shift 4
    local -a binding=()
    if [[ -n $cpu_set ]]; then binding=(taskset -c "$cpu_set"); fi
    if stopping; then exit "$requested_exit"; fi
    env PYTHONPATH="$repo/python" ASTRALS_SIM_LIBRARY="$lib" \
        ASTRA_LOOP_TOKEN="$token" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$visible" \
        ASTRA_FAST_PRECISION=bf16 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        "${binding[@]}" "$python" -u "$trainer" "$@" 8>&- 9>&- > "$logs/$tag.log" 2>&1 &
    pid=$!
    pids+=("$pid")
    # Remove the comm field (which may contain spaces) before indexing starttime.
    local stat
    stat=$(<"/proc/$pid/stat") || fail "$tag exited during startup; see $logs/$tag.log"
    read -r -a stat_fields <<< "${stat##*) }"
    start=${stat_fields[19]}
    printf '%s\t%s\t%s\n' "$pid" "$start" "$token" > "$meta/$group/$tag.pid.tmp"
    mv -f -- "$meta/$group/$tag.pid.tmp" "$meta/$group/$tag.pid"
    if [[ $tag == trainer ]]; then trainer_pid=$pid; else
        collector_tags+=("$tag")
        collector_pids+=("$pid")
    fi
    printf '%s PID %s log %s\n' "$tag" "$pid" "$logs/$tag.log"
}

pause_between_children() {
    local until=$((SECONDS + stagger))
    while ((SECONDS < until)); do
        if stopping; then exit "$requested_exit"; fi
        sleep 1
    done
}

trainer_pid=0
if [[ $mode != cpu ]]; then
    spawn gpu trainer 1 '' --init "$init" --out "$out/best.pt" --device cuda:0 \
        --train-from "$out/shards" --follow-shards --max-shards "$max_shards" \
        --publish-weights "$out/latest.pt" --publish-every 1 --amp-bf16 --fused-adam \
        --distill-loss "$distill_loss" --replay-window "$replay_window" \
        --epochs 2 --minibatch "$minibatch" --microbatch "$microbatch" --lr 2e-05 --kl-limit 0.05 \
        --battle-ppo-weight 0.25 --eval-every 4 --eval-baseline --workers 8 --torch-threads 1
fi
collect=(--init "$init" --collect-only --forever --shard-dir "$out/shards" --watch-weights "$out/latest.pt"
    --batch-size 256 --sims 16 --tau 0.9 --frozen-teacher --dagger-beta "$dagger_beta" --battle-ppo-weight 0.25)
if [[ $mode != cpu ]]; then
    for ((i=0; i<ng; i++)); do
        if ((i > 0)); then pause_between_children; fi
        spawn gpu "g$i" 1 '' "${collect[@]}" --out "$out/g$i-model.pt" --shard-tag "g$i" \
            --device cuda:0 --fast-inference --workers 8 --torch-threads 1 \
            --seed "$((31+i))" --reseed-base "$((45000000000000+i*10000000))"
    done
fi
for ((i=0; i<nc; i++)); do
    if ((${#collector_pids[@]})); then pause_between_children; fi
    spawn cpu "c$i" '' "${cpu_sets[i]}" "${collect[@]}" --out "$out/c$i-model.pt" --shard-tag "c$i" \
        --device cpu --cpu-bf16 --workers "$cpu_workers" --torch-threads "$cpu_threads" \
        --seed "$((101+i))" --reseed-base "$((55000000000000+i*10000000))"
done

while ! stopping; do
    for i in "${!collector_pids[@]}"; do
        if ! kill -0 "${collector_pids[i]}" 2>/dev/null; then
            if stopping; then exit "$requested_exit"; fi
            fail "${collector_tags[i]} exited; see $logs/${collector_tags[i]}.log"
        fi
    done
    if ((trainer_pid)) && ! kill -0 "$trainer_pid" 2>/dev/null; then
        if stopping; then exit "$requested_exit"; fi
        wait "$trainer_pid" || fail "trainer exited unsuccessfully; see $logs/trainer.log"
        ((max_shards > 0)) || fail "trainer exited unexpectedly; see $logs/trainer.log"
        # Reload events alone are insufficient. Require a completed shard from each
        # collector using a published version before sending a graceful stop.
        complete=1
        for tag in "${collector_tags[@]}"; do
            if ! rg -q '^\{"shard": .*"weights_version": [1-9][0-9]*,' "$logs/$tag.log"; then
                complete=0
                break
            fi
        done
        if ((complete)); then exit 0; fi
    fi
    sleep 1
done
exit "$requested_exit"
