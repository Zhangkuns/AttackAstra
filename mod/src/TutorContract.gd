extends RefCounted
## TutorContract: strict validation of the four native responses described in
## docs/mod-tutor/CONTRACT.md section 2.
##
## Why validate at all when the native side is ours? Because the GDScript layer
## must be able to *fall back* instead of drawing garbage. Section 2.1 says the
## three probabilities need not sum to 1 and must never be presented as a win
## probability; section 2.2 says an unexpanded action reports `q: null` with
## `"unsearched": true` rather than inventing a number. A response that breaks
## any of those rules is a bug on the native side, and the honest thing to do is
## refuse it and say so, not to render a plausible-looking lie over the board.
##
## Every validator returns:
##   {"ok": bool, "data": Dictionary, "errors": Array[String]}
## `errors` holds i18n keys (see src/i18n/*.json), never pre-formatted English,
## so the overlay can report a rejection in the player's language.

const MAX_TOP := 3

## Contract section 2: 592 actions, so a packed mask is 74 bytes. The per-action
## form the plain `observe()` FFI returns is 592 bytes, one byte per action.
const ACTION_SPACE := 592
const LEGAL_MASK_BYTES := 74

## Keys the contract allows at the top level of each response. Anything else is
## schema drift and is rejected, per the "reject unknown keys so schema drift
## fails loudly" rule Track C applies to the same JSON.
## `future_clear` and `backend` are diagnostics the real ONNX backend emits alongside
## the contract's fields. They are listed explicitly rather than relaxing the
## unknown-key rule: anything not on this list is still schema drift and still rejected.
const POLICY_KEYS: Array[String] = ["actions", "value_campaign", "value_battle",
	"latency_ms", "truncated", "future_clear", "backend", "error", "error_code"]

## Keys carrying a native failure. A response with any of these is rejected with that
## text, so the overlay can show "model file not found" rather than "malformed
## response": the first is actionable, the second is not.
const ERROR_KEYS: Array[String] = ["error", "error_code"]
const COACH_KEYS: Array[String] = ["actions", "pv", "sims", "latency_ms", "value_kind",
	"value_note", "coach_unavailable", "backend", "stub", "unavailable_reason"]
## `delta_raw` is REQUIRED since CONTRACT 2.3 was amended: severity bands on the
## linear raw-return scale, because `delta_q` is a tanh compression and fixed bands on
## it would mean a different-sized real gap mid-range than at the extremes. `delta_q`
## remains presentation only.
const BLUNDER_KEYS: Array[String] = ["chosen", "best", "delta_raw", "delta_q", "severity",
	"pv", "backend", "stub", "unavailable_reason"]
const ACTION_KEYS_POLICY: Array[String] = ["action", "prob", "label"]
const ACTION_KEYS_COACH: Array[String] = ["action", "prob", "visits", "q", "unsearched", "label"]
const PV_KEYS: Array[String] = ["action", "label"]

const SEVERITIES: Array[String] = ["none", "minor", "major"]

# --- Thresholds from CONTRACT.md section 2.3 ---------------------------------
const SEVERITY_NONE_BELOW := 0.03
const SEVERITY_MINOR_BELOW := 0.10


static func _reject(errors: Array[String], key: String) -> Dictionary:
	errors.append(key)
	return {"ok": false, "data": {}, "errors": errors}


static func _check_keys(dict: Dictionary, allowed: Array[String], errors: Array[String], where: String) -> void:
	for k: Variant in dict.keys():
		var key: String = str(k)
		if not allowed.has(key):
			# Report the offending key by name; the caller formats the message.
			errors.append("error.unknown_key:%s.%s" % [where, key])


static func _is_number(v: Variant) -> bool:
	return typeof(v) == TYPE_FLOAT or typeof(v) == TYPE_INT


static func _is_finite(v: Variant) -> bool:
	if not _is_number(v):
		return false
	var f: float = float(v)
	return not (is_nan(f) or is_inf(f))


## Section 2.1. Legal probabilities are finite and in [0, 1]; the top three are
## sorted by descending `prob` and need not sum to 1.
static func validate_policy(raw: Variant) -> Dictionary:
	var errors: Array[String] = []
	if raw is not Dictionary:
		return _reject(errors, "error.bad_json")
	var dict: Dictionary = raw
	_check_keys(dict, POLICY_KEYS, errors, "policy")
	# A native failure is reported as its own reason, not as "bad actions": the text
	# comes from the backend and names the actual cause.
	if dict.has("error") and not str(dict["error"]).is_empty():
		errors.append("error.native:%s" % str(dict["error"]))
		return {"ok": false, "data": {}, "errors": errors}
	if not dict.has("actions") or dict["actions"] is not Array:
		return _reject(errors, "error.bad_actions")
	var actions: Array = dict["actions"]
	if actions.is_empty() or actions.size() > MAX_TOP:
		return _reject(errors, "error.bad_actions")
	var out: Array[Dictionary] = []
	var seen: Dictionary[int, bool] = {}
	var last_prob := 2.0
	for i: int in actions.size():
		var entry: Variant = actions[i]
		if entry is not Dictionary:
			return _reject(errors, "error.bad_actions")
		var e: Dictionary = entry
		_check_keys(e, ACTION_KEYS_POLICY, errors, "policy.actions[%d]" % i)
		if not e.has("action") or not _is_number(e["action"]):
			return _reject(errors, "error.bad_actions")
		var action: int = int(e["action"])
		if seen.has(action):
			return _reject(errors, "error.bad_actions")
		seen[action] = true
		if not e.has("prob") or not _is_finite(e["prob"]):
			return _reject(errors, "error.bad_prob")
		var prob: float = float(e["prob"])
		if prob < 0.0 or prob > 1.0:
			return _reject(errors, "error.bad_prob")
		if prob > last_prob:
			# Descending order is part of how the overlay assigns rank 1/2/3.
			return _reject(errors, "error.bad_actions")
		last_prob = prob
		out.append({
			"action": action,
			"prob": prob,
			"label": str(e.get("label", "")),
		})
	if errors.size() > 0:
		return _reject(errors, errors[0])
	for key: String in ["value_campaign", "value_battle"]:
		if dict.has(key):
			if not _is_finite(dict[key]):
				return _reject(errors, "error.bad_prob")
			var v: float = float(dict[key])
			if v < -1.0 or v > 1.0:
				return _reject(errors, "error.bad_prob")
	if dict.has("latency_ms") and not (_is_finite(dict["latency_ms"]) and float(dict["latency_ms"]) >= 0.0):
		return _reject(errors, "error.bad_prob")
	return {
		"ok": true,
		"errors": errors,
		"data": {
			"actions": out,
			"value_campaign": float(dict.get("value_campaign", 0.0)),
			"value_battle": float(dict.get("value_battle", 0.0)),
			"latency_ms": float(dict.get("latency_ms", 0.0)),
			"truncated": bool(dict.get("truncated", false)),
			"kind": "policy",
		},
	}


## Section 2.2. `q` is either null with `"unsearched": true`, or finite in
## [-1, 1]. `visits` is a root visit share in [0, 1]. The `coach_unavailable`
## flag is Track C's documented degradation path: policy-only output, never
## fabricated q values.
static func validate_coach(raw: Variant) -> Dictionary:
	var errors: Array[String] = []
	if raw is not Dictionary:
		return _reject(errors, "error.bad_json")
	var dict: Dictionary = raw
	_check_keys(dict, COACH_KEYS, errors, "coach")
	if bool(dict.get("coach_unavailable", false)):
		# Degraded result: no q, no pv, no sims. Accept only the policy payload.
		var inner: Dictionary = {}
		for key: String in ["actions", "latency_ms", "truncated"]:
			if dict.has(key):
				inner[key] = dict[key]
		var policy: Dictionary = validate_policy(inner)
		if not policy["ok"]:
			return policy
		var data: Dictionary = policy["data"]
		data["kind"] = "coach_unavailable"
		data["coach_unavailable"] = true
		# Carried through, not dropped: the degraded answer is the policy's, so this text
		# is the *only* part of the response that says why no search happened. Losing it
		# here made a working refusal (draft screen, no simulator) indistinguishable from
		# an unwired feature, which is the failure this whole file exists to prevent.
		data["unavailable_reason"] = str(dict.get("unavailable_reason", ""))
		return {"ok": true, "errors": errors, "data": data}
	if not dict.has("actions") or dict["actions"] is not Array:
		return _reject(errors, "error.bad_actions")
	var actions: Array = dict["actions"]
	if actions.is_empty() or actions.size() > MAX_TOP:
		return _reject(errors, "error.bad_actions")
	var out: Array[Dictionary] = []
	for i: int in actions.size():
		var entry: Variant = actions[i]
		if entry is not Dictionary:
			return _reject(errors, "error.bad_actions")
		var e: Dictionary = entry
		_check_keys(e, ACTION_KEYS_COACH, errors, "coach.actions[%d]" % i)
		if not e.has("action") or not _is_number(e["action"]):
			return _reject(errors, "error.bad_actions")
		if not e.has("prob") or not _is_finite(e["prob"]) or float(e["prob"]) < 0.0 or float(e["prob"]) > 1.0:
			return _reject(errors, "error.bad_prob")
		if not e.has("visits") or not _is_finite(e["visits"]) or float(e["visits"]) < 0.0 or float(e["visits"]) > 1.0:
			return _reject(errors, "error.bad_prob")
		var record: Dictionary = {
			"action": int(e["action"]),
			"prob": float(e["prob"]),
			"visits": float(e["visits"]),
			"q": null,
			"unsearched": false,
			"label": str(e.get("label", "")),
		}
		var unsearched: bool = bool(e.get("unsearched", false))
		var q: Variant = e.get("q", null)
		if q == null:
			# A null q is only legal when the action was not expanded.
			if not unsearched:
				return _reject(errors, "error.bad_prob")
			record["unsearched"] = true
		else:
			if not _is_finite(q) or float(q) < -1.0 or float(q) > 1.0:
				return _reject(errors, "error.bad_prob")
			if unsearched:
				# Claiming both a value and "not searched" is contradictory.
				return _reject(errors, "error.bad_prob")
			record["q"] = float(q)
		out.append(record)
	var pv_out: Array[Dictionary] = []
	var pv: Variant = dict.get("pv", [])
	if pv is Array:
		for i: int in (pv as Array).size():
			var step: Variant = (pv as Array)[i]
			if step is not Dictionary:
				return _reject(errors, "error.bad_actions")
			_check_keys(step, PV_KEYS, errors, "coach.pv[%d]" % i)
			if not step.has("action") or not _is_number(step["action"]):
				return _reject(errors, "error.bad_actions")
			pv_out.append({"action": int(step["action"]), "label": str(step.get("label", ""))})
	else:
		return _reject(errors, "error.bad_actions")
	if dict.has("sims") and not (_is_number(dict["sims"]) and int(dict["sims"]) >= 0):
		return _reject(errors, "error.bad_prob")
	return {
		"ok": true,
		"errors": errors,
		"data": {
			"actions": out,
			"pv": pv_out,
			"sims": int(dict.get("sims", 0)),
			"latency_ms": float(dict.get("latency_ms", 0.0)),
			"value_kind": str(dict.get("value_kind", "")),
			"value_note": str(dict.get("value_note", "")),
			"kind": "coach",
			"coach_unavailable": false,
		},
	}


## Section 2.3. `delta_q` is a search-value difference in [-1, 1] -- not a
## win-rate difference -- so the UI must word it that way. `severity` must agree
## with the thresholds, which stops the native side from labelling a 0.2 delta
## as "none".
static func validate_blunder(raw: Variant) -> Dictionary:
	var errors: Array[String] = []
	if raw is not Dictionary:
		return _reject(errors, "error.bad_json")
	var dict: Dictionary = raw
	_check_keys(dict, BLUNDER_KEYS, errors, "blunder")
	for key: String in ["chosen", "best"]:
		if not dict.has(key) or not _is_number(dict[key]):
			return _reject(errors, "error.bad_actions")
	# `delta_raw` is the linear raw-return difference, and it is what severity bands
	# on. Required: a blunder object without it cannot be judged, and defaulting it
	# would hide a producer that forgot to send it.
	if not dict.has("delta_raw") or not _is_finite(dict["delta_raw"]):
		return _reject(errors, "error.bad_prob")
	var delta_raw: float = float(dict["delta_raw"])
	# `delta_q` is the tanh presentation value: optional, but if present it must be a
	# real tanh output in [-1,1], not a re-scaled raw number.
	var delta_q: float = 0.0
	if dict.has("delta_q"):
		if not _is_finite(dict["delta_q"]):
			return _reject(errors, "error.bad_prob")
		delta_q = float(dict["delta_q"])
		if delta_q < -1.0 or delta_q > 1.0:
			return _reject(errors, "error.bad_prob")
	var severity: String = str(dict.get("severity", ""))
	if not SEVERITIES.has(severity):
		return _reject(errors, "error.bad_severity")
	if severity != severity_for_delta(delta_raw):
		return _reject(errors, "error.bad_severity")
	var pv_out: Array[Dictionary] = []
	for i: int in (dict.get("pv", []) as Array).size() if dict.get("pv") is Array else 0:
		var step: Variant = (dict["pv"] as Array)[i]
		if step is not Dictionary:
			return _reject(errors, "error.bad_actions")
		pv_out.append({"action": int(step.get("action", -1)), "label": str(step.get("label", ""))})
	return {
		"ok": true,
		"errors": errors,
		"data": {
			"chosen": int(dict["chosen"]),
			"best": int(dict["best"]),
			"delta_raw": delta_raw,
			"delta_q": delta_q,
			"severity": severity,
			"pv": pv_out,
			"kind": "blunder",
		},
	}


## CONTRACT.md section 2.3: none < 0.03, minor < 0.10, major >= 0.10.
##
## Takes the **raw** search-value difference, not `delta_q`. The bands were written for
## a linear quantity; `delta_q` is `tanh(mean)` -- monotone, so ranking survives, but
## non-linear, so a fixed band on it would mean a much larger real gap near the
## extremes than mid-range. Two consumers using different transforms would disagree
## about "major" for the same position.
static func severity_for_delta(delta_raw: float) -> String:
	var magnitude: float = absf(delta_raw)
	if magnitude < SEVERITY_NONE_BELOW:
		return "none"
	if magnitude < SEVERITY_MINOR_BELOW:
		return "minor"
	return "major"


## Cross-check a validated response against the legal mask we sent. The contract
## says `prob` is mass renormalised over legal actions only, so an entry outside
## the mask is a native bug and must not be drawn on the board.
static func actions_are_legal(actions: Array[Dictionary], legal_bits: PackedByteArray) -> bool:
	if legal_bits.size() != 74:
		# 592 bits = 74 bytes, big-endian bit order per python/astrals.py.
		return false
	for entry: Dictionary in actions:
		var action: int = int(entry["action"])
		if action < 0 or action >= 592:
			return false
		if not bit_is_set(legal_bits, action):
			return false
	return true


## Bit `index` in the 592-bit, 74-byte, big-endian-order mask used by
## python/astrals.py: the first action is the high bit of byte 0, and bit
## numbering within a byte runs from the most significant bit down.
static func bit_is_set(bits: PackedByteArray, index: int) -> bool:
	var byte_index: int = index >> 3
	if byte_index < 0 or byte_index >= bits.size():
		return false
	var shift: int = 7 - (index & 7)
	return (bits[byte_index] >> shift) & 1 == 1


static func set_bit(bits: PackedByteArray, index: int) -> void:
	var byte_index: int = index >> 3
	if byte_index < 0 or byte_index >= bits.size():
		return
	var shift: int = 7 - (index & 7)
	bits[byte_index] = bits[byte_index] | (1 << shift)


## Pack the 592-byte one-byte-per-action mask that the native `observe()` FFI
## returns into the 74-byte packed form the contract's `legal_bits` argument wants.
##
## This distinction is a real trap and Track B flagged it: the simulator's
## `observe()` writes one byte per action (592 bytes, each 0 or 1), while
## `tutor_policy` and `python/astrals.py` expect packed bits (74 bytes, MSB-first
## within each byte). Passing the 592-byte form straight through would be accepted
## by a length-insensitive validator and would then be read as 74 bytes of
## unrelated data -- silently picking wrong actions for every index >= 8 while the
## top-3 still looked plausible.
##
## Accepts either form and reports which it saw, so a caller cannot get the two
## confused silently:
##   74 bytes  -> assumed already packed, returned as-is (`already_packed: true`)
##   592 bytes -> packed here (`already_packed: false`)
## Any other length is an error, not a guess.
static func pack_bits(mask: PackedByteArray) -> Dictionary:
	if mask.size() == LEGAL_MASK_BYTES:
		return {"ok": true, "bits": mask.duplicate(), "already_packed": true,
			"error": ""}
	if mask.size() != ACTION_SPACE:
		return {
			"ok": false, "bits": PackedByteArray(), "already_packed": false,
			"error": "expected %d packed bytes or %d raw bytes, got %d"
				% [LEGAL_MASK_BYTES, ACTION_SPACE, mask.size()],
		}
	var packed := PackedByteArray()
	packed.resize(LEGAL_MASK_BYTES)
	packed.fill(0)
	for action: int in ACTION_SPACE:
		# Truthiness, not `== 1`: the FFI writes 0/1 today, but a 255 would also
		# mean legal and must not be silently dropped.
		if mask[action] != 0:
			set_bit(packed, action)
	return {"ok": true, "bits": packed, "already_packed": false, "error": ""}


## Verify a packed mask round-trips to the same set of actions as the raw form.
## Used by the smoke test as the assertion for `pack_bits`.
static func unpack_actions(bits: PackedByteArray) -> PackedInt32Array:
	var out := PackedInt32Array()
	if bits.size() != LEGAL_MASK_BYTES:
		return out
	for action: int in ACTION_SPACE:
		if bit_is_set(bits, action):
			out.append(action)
	return out
