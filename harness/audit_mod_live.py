"""Read-only simulator round trip through the live wire, NOT a game oracle.

Set ASTRALS_SIM_LIBRARY to the installed library. No model or training run.
The projection mirrors the information available to the current bridge, giving
it the simulator's true role order, effective ranges, used bits and recent actor.
It isolates reconstruction loss before GDScript path filtering and UI handling.
"""

import argparse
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


def project(encode, seed, snap, obs, version=2, root_mask=None):
    # Frozen snapshot offsets in docs/mod-tutor/SNAPSHOT.md. Live wire fields
    # from LiveBuffers::pack. V1 projects d6816a2; V2 supplies full live state.
    if len(snap) != 12448 or obs.shape != (448,) or obs[0] != 0:
        raise ValueError('expected a v8 live-compatible battle fixture')
    count = snap[69]
    spawn = (snap[5336], snap[5334], snap[5335]) if version == 2 else (0, 0, 0)
    header = struct.pack('<8s8HQI3H2xI', b'ASTRLIVE', version, 448, count, 0, obs[3],
                         3 * obs[1] + obs[2], obs[6], obs[228] - 1, seed, obs[4],
                         *spawn, struct.unpack_from('<I', snap, 65)[0])
    units = []
    modifiers = []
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
        def word(offset):
            return struct.unpack_from('<H', u, offset)[0]
        modifiers.append(struct.pack('<20i', *u[11:16], u[19], speed, word(9), word(20),
                                     word(16), u[18], u[30], haste, u[33], word(34),
                                     word(36), u[38], word(39), word(22), word(24)))
    party = bytes(row[0] for row in units[:3])
    extra = struct.pack('<74x4H', *obs[229:233])
    if version == 2:
        pairs = obs[245:259]
        temporary = sum(1 << i for i, v in enumerate(struct.unpack_from('<12h', snap, 5415)) if v)
        spent, since_reflection, this_turn = struct.unpack_from('<3H', snap, 5439)
        state = [int(obs[7]), *obs[444:447], obs[447], obs[443], obs[5], spent,
                 *obs[273:276], *struct.unpack_from('<3H', snap, 5381), temporary,
                 *([0] * 12), this_turn, since_reflection, int(obs[273]), *([0] * 10)]
        extra = (struct.pack('<12HH14H68x4H40i', *obs[233:245], np.count_nonzero(pairs[::2]),
                             *pairs, *obs[229:233], *state)
                 + (bytes([255]) * 74 if root_mask is None else root_mask) + b''.join(modifiers))
    out = np.empty(448, np.int16)
    bits = np.empty(74, np.uint8)
    preview = np.empty((592, 10), np.int16)
    rc = encode(header, len(header), b''.join(units), count*12, party, extra, len(extra),
                out.ctypes.data, bits.ctypes.data, preview.ctypes.data)
    if rc != 0:
        raise RuntimeError(f'live projection rejected: {seed=} {rc=}')
    return out, np.unpackbits(bits).astype(bool), preview


def inspect(batch, encode, seed, stage, version):
    observations, masks = batch.observe()
    obs, mask = observations[0], masks[0]
    live, legal, preview = project(encode, seed, batch.snapshot(0), obs, version)
    diff = (batch.battle_previews()[0] != preview).any(axis=1)
    indices = lambda x: np.flatnonzero(x).tolist()
    return dict(seed=seed, stage=stage, scenario=int(obs[3]),
                obs_diff=indices(obs != live), missing=indices(mask & ~legal),
                extra=indices(legal & ~mask), legal=indices(mask),
                shared_preview_diff=indices(diff & mask & legal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wire', type=int, choices=[1, 2], default=2)
    parser.add_argument('--strict', action='store_true', help='fail on any mismatch')
    args = parser.parse_args()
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
            rows.append(inspect(batch, encode, seed, 'opening', args.wire))
            for name, lo, hi in [('basic', 1, 94), ('scroll', 216, 220),
                                 ('summon', 220, 592), ('end_turn', 0, 1)]:
                _, mask = batch.restore_into(0, initial)
                choices = np.flatnonzero(mask[0, lo:hi]) + lo
                if len(choices):
                    obs, _, _ = batch.step([int(choices[0])])
                    if obs[0, 0] == 0:
                        rows.append(inspect(batch, encode, seed, name, args.wire))
    print(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=rows)))
    if args.strict and (len(rows) != 60 or any(row[key] for row in rows for key in
            ('obs_diff', 'missing', 'extra', 'shared_preview_diff'))):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
