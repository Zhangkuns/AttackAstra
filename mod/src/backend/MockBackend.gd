extends RefCounted
## MockBackend: a deterministic stand-in for the native tutor.
##
## Contract section 6: "D codes against the JSON contract with a mock backend and
## must not require C to be finished." So this produces exactly the shapes that
## `TutorContract.validate_policy` / `validate_coach` / `validate_blunder`
## accept, from the observation and mask the caller hands in -- no native code,
## no model, no simulator.
##
## It is deliberately NOT a plausible-looking fake tutor: every result carries
## `backend: "mock"` and the overlay labels itself as such (see
## `strip.backend.mock` / `overlay.backend.mock` in the string tables). Nothing
## downstream may present a mock number as advice.
##
## Ranking rule, so the numbers are at least self-consistent: pick the lowest
## three set bits of the legal mask (a stable, inspectable choice), then assign a
## descending geometric probability sequence that is renormalised over those
## three only. That mirrors the contract's "softmax mass over legal actions
## only" wording without pretending to be a model.

const KIND := "mock"
const MAX_ITEMS := 3

## Deterministic, documented priors. Not tuned; the point is that the ordering is
## stable across runs so the smoke test can assert exact values.
const PRIOR_SHARES: Array[float] = [0.41, 0.22, 0.14]


func describe() -> Dictionary:
	return {"kind": KIND, "loaded": false, "reason": "overlay.backend.mock_reason.absent"}


func tutor_init(_model_path: String, _threads: int) -> int:
	# OK is 0 in Godot's Error enum; a mock has nothing to fail at.
	return OK


## `legal_bits` is the 592-bit / 74-byte mask in the MSB-first order pinned by
## CONTRACT.md section 2 (`(bits[a >> 3] >> (7 - (a & 7))) & 1`). Note that
## python/astrals.py never packs a mask -- it exposes bool[N,592] decoded from the
## FFI's byte-per-action array -- so citing it as the pack's source would send a
## reader to the wrong place. `TutorContract.pack_bits` is the one conversion.
## Returns a policy response; the caller validates it like a native one.
func tutor_policy(legal_bits: PackedByteArray, labels: Dictionary = {}) -> Dictionary:
	var actions: Array[Dictionary] = []
	var picked: Array[int] = _first_legal_actions(legal_bits, MAX_ITEMS)
	var total := 0.0
	for i: int in picked.size():
		total += PRIOR_SHARES[i]
	# Renormalise over the actions actually reported, so the three numbers are a
	# probability distribution conditional on the reported set. The contract
	# permits a top-3 that does not sum to 1; this mock chooses to sum to 1 and
	# says so in the docstring rather than leaving it ambiguous.
	var out_actions: Array[Dictionary] = []
	for i: int in picked.size():
		var prob: float = PRIOR_SHARES[i] / total if total > 0.0 else 0.0
		out_actions.append({
			"action": picked[i],
			"prob": snappedf(prob, 0.0001),
			"label": str(labels.get(picked[i], "")),
		})
	actions = out_actions
	return {
		"actions": actions,
		"value_campaign": 0.0,
		"value_battle": 0.0,
		"latency_ms": 0.0,
		"truncated": picked.size() < MAX_ITEMS,
	}


## Coach needs the Track A snapshot bridge, which a mock does not have. The
## contract's documented degradation is a policy-only answer flagged
## `coach_unavailable`; we return exactly that rather than inventing q values.
func tutor_coach(legal_bits: PackedByteArray, labels: Dictionary = {}) -> Dictionary:
	var policy: Dictionary = tutor_policy(legal_bits, labels)
	return {
		"actions": policy["actions"],
		"latency_ms": 0.0,
		"truncated": policy["truncated"],
		"coach_unavailable": true,
	}


## Blunder review needs search values too, so the mock cannot produce a real
## delta. It reports the honest "no search available" case: identical chosen and
## best, delta 0, severity none, and `coach_unavailable` so the strip shows
## "Coach needs a simulator snapshot" instead of a confident 0.
func tutor_blunder(_chosen: int, legal_bits: PackedByteArray, labels: Dictionary = {}) -> Dictionary:
	var picked: Array[int] = _first_legal_actions(legal_bits, 1)
	var best: int = picked[0] if not picked.is_empty() else -1
	return {
		"chosen": best,
		"best": best,
		# Both scales, because CONTRACT 2.3 requires `delta_raw` and bands severity on
		# it. Both are 0: the mock has no search, so it claims no gap.
		"delta_raw": 0.0,
		"delta_q": 0.0,
		"severity": "none",
		"pv": [],
		"coach_unavailable": true,
	}


## Lowest set bits, ascending. Uses the MSB-first order pinned by CONTRACT.md
## section 2: bit 0 is the most significant bit of byte 0.
static func _first_legal_actions(bits: PackedByteArray, count: int) -> Array[int]:
	var out: Array[int] = []
	var total_bits: int = bits.size() * 8
	for index: int in total_bits:
		var byte_index: int = index >> 3
		var shift: int = 7 - (index & 7)
		if (bits[byte_index] >> shift) & 1 == 1:
			out.append(index)
			if out.size() >= count:
				break
	return out


## Build a legal mask with `actions` set, for tests and for the standalone
## overlay preview. Produces the contract's 74-byte MSB-first layout.
static func build_mask(actions: Array[int], action_space: int = 592) -> PackedByteArray:
	var bits := PackedByteArray()
	bits.resize(int(ceil(action_space / 8.0)))
	bits.fill(0)
	for action: int in actions:
		if action < 0 or action >= action_space:
			continue
		var byte_index: int = action >> 3
		var shift: int = 7 - (action & 7)
		bits[byte_index] = bits[byte_index] | (1 << shift)
	return bits
