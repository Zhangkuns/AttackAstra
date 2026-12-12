"""Read-only simulator round trip through the d6816a2 live wire, NOT a game oracle.

Set ASTRALS_SIM_LIBRARY to the installed library. No model or training run.
The projection mirrors the information available to the current bridge, giving
it the simulator's true role order, effective ranges, used bits and recent actor.
It isolates reconstruction loss before GDScript path filtering and UI handling.
"""

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from astrals import Batch


def project(encode, seed, snap, obs):
    # Frozen snapshot offsets in docs/mod-tutor/SNAPSHOT.md. Live wire fields
    # from LiveBuffers::pack. No summon/equipped arrays supplied by d6816a2.
    if len(snap) != 12448 or obs.shape != (448,) or obs[0] != 0:
        raise ValueError('expected a v8 live-compatible battle fixture')
    count = snap[69]
    header = struct.pack('<8s8HQI3H2xI', b'ASTRLIVE', 1, 448, count, 0, obs[3],
                         3 * obs[1] + obs[2], obs[6], obs[228] - 1, seed, obs[4],
                         0, 0, 0, struct.unpack_from('<I', snap, 65)[0])
    units = []
    for i in range(count):
        u = snap[70 + 41*i:111 + 41*i]
        job, tile, hp, max_hp, used, revenge = struct.unpack_from('<BBHHBH', u)
        haste, speed, _, bonus = struct.unpack_from('<HHBh', u, 26)
        reach = 0
        if i < 3:
            reach = min(9, max(1, (3, 2, 4)[i] + haste + speed - u[12] + bonus))
        flags = u[12] | (u[33] << 1) | (u[15] << 2) | (int(i+1 == obs[273]) << 3)
        # As in Godot, supply effective maximum health for a living unit.
        if hp:
            max_hp = obs[8 + 7*tile + 5]
        units.append(struct.pack('<BBHHBBHBB', job, tile, hp, max_hp, used, reach,
                                 revenge, flags, min(255, haste)))
    party = bytes(row[0] for row in units[:3])
    extra = struct.pack('<74x4H', *obs[229:233])
    out = np.empty(448, np.int16)
    bits = np.empty(74, np.uint8)
    preview = np.empty((592, 10), np.int16)
    rc = encode(header, len(header), b''.join(units), count*12, party, extra, len(extra),
                out.ctypes.data, bits.ctypes.data, preview.ctypes.data)
    if rc != 0:
        raise RuntimeError(f'live projection rejected: {seed=} {rc=}')
    return out, np.unpackbits(bits).astype(bool), preview


def inspect(batch, encode, seed, stage):
    observations, masks = batch.observe()
    obs, mask = observations[0], masks[0]
    live, legal, preview = project(encode, seed, batch.snapshot(0), obs)
    diff = (batch.battle_previews()[0] != preview).any(axis=1)
    indices = lambda x: np.flatnonzero(x).tolist()
    return dict(seed=seed, stage=stage, scenario=int(obs[3]),
                obs_diff=indices(obs != live), missing=indices(mask & ~legal),
                extra=indices(legal & ~mask), legal=indices(mask),
                shared_preview_diff=indices(diff & mask & legal))


def main():
    path = Path(os.environ['ASTRALS_SIM_LIBRARY']).resolve()
    lib = C.CDLL(str(path))
    encode = lib.astrals_v8_legend_obs_from_live
    p, n = C.c_void_p, C.c_size_t
    encode.argtypes = [p, n, p, n, p, p, n, p, p, p]
    encode.restype = C.c_int32
    rows = []
    for i, seed in enumerate([1770850182, *range(1, 12)]):
        with Batch([seed], scenario='legend-full') as batch:
            for shift in (0, 1, 2, 0):
                choices = np.flatnonzero(batch.observe()[1][0])
                batch.step([int(choices[(i + shift) % len(choices)])])
            initial = batch.snapshot(0)
            rows.append(inspect(batch, encode, seed, 'opening'))
            for name, lo, hi in [('basic', 1, 94), ('scroll', 216, 220),
                                 ('summon', 220, 592), ('end_turn', 0, 1)]:
                _, mask = batch.restore_into(0, initial)
                choices = np.flatnonzero(mask[0, lo:hi]) + lo
                if len(choices):
                    obs, _, _ = batch.step([int(choices[0])])
                    if obs[0, 0] == 0:
                        rows.append(inspect(batch, encode, seed, name))
    print(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=rows)))


if __name__ == '__main__':
    main()
