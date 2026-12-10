"""Strict validator and serialiser for the frozen tutor JSON contract (v1).

Reference: ``docs/mod-tutor/CONTRACT.md`` section 2.  Three response objects
are defined there -- *policy* (Intuition), *coach*, and *blunder* -- and every
consumer (the Python engine here, the Rust worker behind the GDExtension, the
GDScript overlay) must emit exactly those keys.

Design rules enforced here
--------------------------
* Unknown keys are rejected.  A typo or an extra field is schema drift, and it
  fails loudly instead of silently reaching the Godot overlay.
* No numpy scalars escape: every validated object is rebuilt with plain Python
  ``int``/``float``/``bool``/``str`` so ``json.dumps(..., allow_nan=False)``
  cannot emit ``NaN``/``Infinity`` (invalid JSON) or ``numpy.float32``.
* Ordering is meaningful: entries are ranked, so ``prob`` must be
  non-increasing and actions must be distinct.  Rank 1 is the recommendation.
* ``prob`` is softmax mass renormalised over *legal* actions only, and only the
  top three are reported, so the three entries may sum to less than one -- but
  never to more (three disjoint masses cannot exceed the total mass).
* ``q`` is ``null`` exactly when the root edge was never expanded, in which
  case ``unsearched`` must be true.  A number is never invented.
* ``severity`` is derived from ``delta_q`` with the frozen thresholds, so a
  caller cannot claim "none" for a large delta.

The module is dependency-free (stdlib only) so Track D can mirror it and so it
can be imported on a CPU-only machine without torch/onnxruntime.
"""

from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "ACTION_COUNT",
    "TOP_K",
    "SEVERITIES",
    "SEVERITY_NONE_BELOW",
    "SEVERITY_MINOR_BELOW",
    "ContractError",
    "severity_for_delta",
    "tanh",
    "policy_result",
    "coach_result",
    "coach_unavailable_result",
    "blunder_result",
    "blunder_unavailable_result",
    "validate_policy",
    "validate_coach",
    "validate_blunder",
    "validate",
    "check_against_mask",
    "decode_legal_bits",
    "dumps",
]

#: ABI v6 action space (``python/astrals.py``, ``python/entity_v2.py``).
ACTION_COUNT = 592
#: ``legal_bits`` is the 74-byte / 592-bit big-endian mask from ``astrals.py``.
LEGAL_BYTES = ACTION_COUNT // 8

#: Only the top three actions are ever reported.
TOP_K = 3
SEVERITIES = ("none", "minor", "major")
#: ``docs/mod-tutor/CONTRACT.md`` 2.3: ``none`` < 0.03, ``minor`` < 0.10.
SEVERITY_NONE_BELOW = 0.03
SEVERITY_MINOR_BELOW = 0.10

# Floating-point slack for invariants that are exact in real arithmetic.
_EPS = 1.0e-6


class ContractError(ValueError):
    """Raised when an object violates the frozen v1 JSON contract."""


# ---------------------------------------------------------------------------
# scalar helpers


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(value: Any, where: str, *, low: int, high: int) -> int:
    if not _is_int(value):
        raise ContractError(f"{where}: expected an integer, got {type(value).__name__} {value!r}")
    if not low <= value <= high:
        raise ContractError(f"{where}: {value} outside [{low}, {high}]")
    return int(value)


def _require_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{where}: expected a number, got {type(value).__name__} {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ContractError(f"{where}: must be finite, got {number!r}")
    return number


def _require_unit(value: Any, where: str) -> float:
    number = _require_number(value, where)
    if not 0.0 <= number <= 1.0:
        raise ContractError(f"{where}: {number} outside [0, 1]")
    return number


def _require_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{where}: expected a boolean, got {type(value).__name__} {value!r}")
    return value


def _require_str(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ContractError(f"{where}: expected a string, got {type(value).__name__} {value!r}")
    if not value:
        raise ContractError(f"{where}: must not be empty")
    return value


def _require_keys(
    obj: Any,
    where: str,
    *,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ContractError(f"{where}: expected an object, got {type(obj).__name__}")
    keys = set(obj)
    allowed = set(required) | set(optional)
    unknown = keys - allowed
    if unknown:
        raise ContractError(f"{where}: unknown key(s) {sorted(unknown)}; allowed {sorted(allowed)}")
    missing = set(required) - keys
    if missing:
        raise ContractError(f"{where}: missing required key(s) {sorted(missing)}")
    return obj


# ---------------------------------------------------------------------------
# legal mask


def decode_legal_bits(legal_bits: Any) -> bytes:
    """Return the 74-byte MSB-first mask verbatim, rejecting any other length.

    ``astrals.py`` packs 592 bits into 74 bytes with ``numpy.packbits``
    (big-endian within each byte), so action ``a`` is byte ``a // 8``, bit
    ``a % 8`` counted from the most significant bit.  Track A confirmed this on
    the archive: MSB unpacking makes every recorded chosen action legal,
    LSB unpacking only 27.4%.

    The native ``observe()`` FFI returns one *byte per action* (592 bytes), so a
    caller that forgets to pack gets a specific error rather than a silent
    misread.
    """
    if isinstance(legal_bits, (bytes, bytearray, memoryview)):
        raw = bytes(legal_bits)
    else:
        # Accept any integer sequence (numpy uint8 array included).
        try:
            raw = bytes(int(v) for v in legal_bits)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"legal_bits: expected 74 bytes, got {type(legal_bits).__name__}") from exc
    if len(raw) != LEGAL_BYTES:
        hint = ""
        if len(raw) == ACTION_COUNT:
            hint = (" -- that looks like the native observe() one-hot form (592 bytes); "
                    "pack it MSB-first first (engine.pack_legal / np.packbits)")
        raise ContractError(f"legal_bits: expected {LEGAL_BYTES} bytes, got {len(raw)}{hint}")
    return raw


def check_against_mask(result: Mapping[str, Any], legal: Sequence[bool], where: str = "result") -> None:
    """Assert every reported action is legal in ``legal`` (592 booleans)."""
    if len(legal) != ACTION_COUNT:
        raise ContractError(f"{where}: legal mask must have {ACTION_COUNT} entries, got {len(legal)}")
    for index, entry in enumerate(result["actions"]):
        action = entry["action"]
        if not bool(legal[action]):
            raise ContractError(f"{where}.actions[{index}]: action {action} is illegal under the mask")


# ---------------------------------------------------------------------------
# action entries


def _check_action_entry(entry: Any, where: str, *, coach: bool) -> dict:
    required = ("action", "prob", "visits", "q") if coach else ("action", "prob", "label")
    optional = ("label", "unsearched") if coach else ()
    entry = _require_keys(entry, where, required=required, optional=optional)
    out = {
        "action": _require_int(entry["action"], f"{where}.action", low=0, high=ACTION_COUNT - 1),
        "prob": _require_unit(entry["prob"], f"{where}.prob"),
    }
    if "label" in entry:
        out["label"] = _require_str(entry["label"], f"{where}.label")
    if coach:
        out["visits"] = _require_unit(entry["visits"], f"{where}.visits")
        q = entry["q"]
        unsearched = _require_bool(entry.get("unsearched", False), f"{where}.unsearched")
        if q is None:
            if not unsearched:
                raise ContractError(f"{where}: q is null but unsearched is false")
            out["q"] = None
            out["unsearched"] = True
        else:
            if unsearched:
                raise ContractError(f"{where}: q is present but unsearched is true")
            number = _require_number(q, f"{where}.q")
            if not -1.0 <= number <= 1.0:
                raise ContractError(f"{where}.q: {number} outside [-1, 1] (contract 2.2)")
            out["q"] = number
            # ``unsearched`` is emitted only when true; the frozen example in
            # contract 2.2 shows a searched entry as {action, prob, visits, q}.
    return out


def _check_ranked(entries: Sequence[Mapping[str, Any]], where: str, *, key: str = "prob") -> None:
    """Ranking, distinctness and mass invariants for a reported top-k list.

    ``key`` is the ordering field: ``prob`` for Intuition (contract 2.1 defines
    the top three by policy mass) and ``visits`` for Coach (contract 2.2 ranks
    by root visit share).  Either way the reported subset is disjoint, so its
    mass can never exceed one.
    """
    if not 1 <= len(entries) <= TOP_K:
        raise ContractError(f"{where}: expected 1..{TOP_K} ranked entries, got {len(entries)}")
    actions = [entry["action"] for entry in entries]
    if len(set(actions)) != len(actions):
        raise ContractError(f"{where}: duplicate action ids {actions}")
    values = [entry[key] for entry in entries]
    for index in range(1, len(values)):
        if values[index] > values[index - 1] + _EPS:
            raise ContractError(
                f"{where}: rank order broken at {index} "
                f"({values[index]} > {values[index - 1]} on {key!r})"
            )
    # Disjoint action masses: the reported subset can never carry more than 1.
    if sum(values) > 1.0 + _EPS:
        raise ContractError(f"{where}: reported {key} values sum to {sum(values)!r} > 1")


# ---------------------------------------------------------------------------
# constructors (engine side)


def policy_result(
    actions: Iterable[Mapping[str, Any]],
    *,
    value_campaign: float,
    value_battle: float,
    latency_ms: float,
    truncated: bool,
) -> dict:
    """Build (and validate) an Intuition/policy object (contract 2.1)."""
    return validate_policy(
        {
            "actions": [dict(entry) for entry in actions],
            "value_campaign": float(value_campaign),
            "value_battle": float(value_battle),
            "latency_ms": float(latency_ms),
            "truncated": bool(truncated),
        }
    )


def coach_result(
    actions: Iterable[Mapping[str, Any]],
    *,
    pv: Iterable[Mapping[str, Any]],
    sims: int,
    latency_ms: float,
    value_note: str,
) -> dict:
    """Build (and validate) a full Coach object (contract 2.2)."""
    return validate_coach(
        {
            "actions": [dict(entry) for entry in actions],
            "pv": [dict(entry) for entry in pv],
            "sims": int(sims),
            "latency_ms": float(latency_ms),
            "value_kind": "search_q",
            "value_note": value_note,
        }
    )


def coach_unavailable_result(
    actions: Iterable[Mapping[str, Any]],
    *,
    latency_ms: float,
    value_note: str,
) -> dict:
    """Policy-only Coach object emitted when no simulator snapshot exists.

    Nothing about ``visits``/``q`` is invented: the entries keep the policy
    shape and ``coach_unavailable`` tells the overlay to hide the search strip.
    """
    return validate_coach(
        {
            "actions": [dict(entry) for entry in actions],
            "pv": [],
            "sims": 0,
            "latency_ms": float(latency_ms),
            "value_kind": "policy_prob",
            "value_note": value_note,
            "coach_unavailable": True,
        }
    )


def severity_for_delta(delta: float) -> str:
    """Map a *linear* raw-mean gap to the frozen severity band (contract 2.3).

    The band is applied to ``delta_raw`` -- the raw search-mean difference -- not
    to the presented ``delta_q``.  ``q = tanh(mean)`` is monotone but not linear,
    so a fixed band on ``delta_q`` would mean a different raw gap in the middle
    of the range than at the extremes, and two consumers would classify the same
    position differently.  Severity must come from the linear quantity.
    """
    delta = _require_number(delta, "delta_raw")
    if delta < 0:
        raise ContractError(f"delta_raw: must be non-negative, got {delta}")
    if delta < SEVERITY_NONE_BELOW:
        return "none"
    if delta < SEVERITY_MINOR_BELOW:
        return "minor"
    return "major"


def blunder_result(
    *,
    chosen: int,
    best: int,
    delta_raw: float,
    pv: Iterable[Mapping[str, Any]],
    delta_q: float | None = None,
) -> dict:
    """Build (and validate) a Blunder object (contract 2.3).

    ``delta_raw`` is authoritative for ``severity``; ``delta_q`` is the
    tanh-compressed presentation value and defaults to ``tanh(delta_raw)``.
    """
    delta_q = tanh(delta_raw) if delta_q is None else float(delta_q)
    return validate_blunder(
        {
            "chosen": int(chosen),
            "best": int(best),
            "delta_raw": float(delta_raw),
            "delta_q": float(delta_q),
            "severity": severity_for_delta(delta_raw),
            "pv": [dict(entry) for entry in pv],
        }
    )


def tanh(value: float) -> float:
    """The compression the contract applies to a raw search mean."""
    return float(math.tanh(float(value)))


def blunder_unavailable_result(*, chosen: int) -> dict:
    """Blunder object for the no-snapshot case: no invented best/severity."""
    return validate_blunder(
        {
            "chosen": int(chosen),
            "best": None,
            "delta_raw": None,
            "delta_q": None,
            "severity": None,
            "pv": [],
            "coach_unavailable": True,
        }
    )


# ---------------------------------------------------------------------------
# validators


def validate_policy(result: Any) -> dict:
    """Validate an Intuition/policy response (contract 2.1) and canonicalise it."""
    result = _require_keys(
        result,
        "policy",
        required=("actions", "value_campaign", "value_battle", "latency_ms", "truncated"),
    )
    actions = result["actions"]
    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        raise ContractError(f"policy.actions: expected a list, got {type(actions).__name__}")
    entries = [_check_action_entry(entry, f"policy.actions[{i}]", coach=False)
               for i, entry in enumerate(actions)]
    _check_ranked(entries, "policy.actions")
    latency = _require_number(result["latency_ms"], "policy.latency_ms")
    if latency < 0:
        raise ContractError(f"policy.latency_ms: must be non-negative, got {latency}")
    return {
        "actions": entries,
        "value_campaign": _require_unit(result["value_campaign"], "policy.value_campaign"),
        "value_battle": _require_unit(result["value_battle"], "policy.value_battle"),
        "latency_ms": latency,
        "truncated": _require_bool(result["truncated"], "policy.truncated"),
    }


def _check_pv(pv: Any, where: str, *, allow_empty: bool) -> list:
    if not isinstance(pv, Sequence) or isinstance(pv, (str, bytes)):
        raise ContractError(f"{where}: expected a list, got {type(pv).__name__}")
    if not pv and not allow_empty:
        raise ContractError(f"{where}: a full Coach result needs a principal variation")
    if len(pv) > TOP_K:
        raise ContractError(f"{where}: expected at most {TOP_K} moves, got {len(pv)}")
    out = []
    for index, entry in enumerate(pv):
        entry = _require_keys(entry, f"{where}[{index}]", required=("action", "label"))
        out.append(
            {
                "action": _require_int(entry["action"], f"{where}[{index}].action",
                                       low=0, high=ACTION_COUNT - 1),
                "label": _require_str(entry["label"], f"{where}[{index}].label"),
            }
        )
    actions = [entry["action"] for entry in out]
    if len(set(actions)) != len(actions):
        raise ContractError(f"{where}: duplicate action ids {actions}")
    return out


def validate_coach(result: Any) -> dict:
    """Validate a Coach response (contract 2.2), full *or* degraded.

    Degraded shape (``coach_unavailable`` true): policy-shaped actions with no
    ``visits``/``q``, an empty ``pv``, ``sims == 0`` and ``value_kind``
    ``policy_prob``.  Full shape: every action carries ``visits`` and a ``q``
    or an explicit ``unsearched`` flag, ``sims >= 1`` and ``value_kind``
    ``search_q``.
    """
    result = _require_keys(
        result,
        "coach",
        required=("actions", "pv", "sims", "latency_ms", "value_kind", "value_note"),
        optional=("coach_unavailable",),
    )
    unavailable = _require_bool(result.get("coach_unavailable", False), "coach.coach_unavailable")
    actions = result["actions"]
    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        raise ContractError(f"coach.actions: expected a list, got {type(actions).__name__}")
    entries = [_check_action_entry(entry, f"coach.actions[{i}]", coach=not unavailable)
               for i, entry in enumerate(actions)]
    _check_ranked(entries, "coach.actions", key="visits" if not unavailable else "prob")
    sims = _require_int(result["sims"], "coach.sims", low=0, high=1 << 31)
    latency = _require_number(result["latency_ms"], "coach.latency_ms")
    if latency < 0:
        raise ContractError(f"coach.latency_ms: must be non-negative, got {latency}")
    value_kind = _require_str(result["value_kind"], "coach.value_kind")
    pv = _check_pv(result["pv"], "coach.pv", allow_empty=unavailable)
    if unavailable:
        if value_kind != "policy_prob":
            raise ContractError(f"coach.value_kind: degraded result must be 'policy_prob', got {value_kind!r}")
        if sims != 0:
            raise ContractError(f"coach.sims: degraded result must report 0 simulations, got {sims}")
        return {
            "actions": entries,
            "pv": pv,
            "sims": sims,
            "latency_ms": latency,
            "value_kind": value_kind,
            "value_note": _require_str(result["value_note"], "coach.value_note"),
            "coach_unavailable": True,
        }
    if value_kind != "search_q":
        raise ContractError(f"coach.value_kind: full result must be 'search_q', got {value_kind!r}")
    if sims < 1:
        raise ContractError("coach.sims: a full result must report at least one simulation")
    if not any(entry["q"] is not None for entry in entries):
        raise ContractError("coach.actions: a full result needs at least one searched edge")
    visits = sum(entry["visits"] for entry in entries)
    if visits > 1.0 + _EPS:
        raise ContractError(f"coach.actions: visit shares sum to {visits!r} > 1")
    return {
        "actions": entries,
        "pv": pv,
        "sims": sims,
        "latency_ms": latency,
        "value_kind": value_kind,
        "value_note": _require_str(result["value_note"], "coach.value_note"),
        "coach_unavailable": False,
    }


def validate_blunder(result: Any) -> dict:
    """Validate a Blunder response (contract 2.3), full *or* degraded.

    ``severity`` bands on ``delta_raw`` (linear), not ``delta_q`` (tanh).
    """
    result = _require_keys(
        result,
        "blunder",
        required=("chosen", "best", "delta_raw", "delta_q", "severity", "pv"),
        optional=("coach_unavailable",),
    )
    unavailable = _require_bool(result.get("coach_unavailable", False), "blunder.coach_unavailable")
    chosen = _require_int(result["chosen"], "blunder.chosen", low=0, high=ACTION_COUNT - 1)
    pv = _check_pv(result["pv"], "blunder.pv", allow_empty=unavailable)
    if unavailable:
        for key in ("best", "delta_raw", "delta_q", "severity"):
            if result[key] is not None:
                raise ContractError(f"blunder.{key}: must be null when coach_unavailable is true")
        return {"chosen": chosen, "best": None, "delta_raw": None, "delta_q": None,
                "severity": None, "pv": pv, "coach_unavailable": True}
    best = _require_int(result["best"], "blunder.best", low=0, high=ACTION_COUNT - 1)
    delta_raw = _require_number(result["delta_raw"], "blunder.delta_raw")
    if delta_raw < 0:
        raise ContractError(f"blunder.delta_raw: must be non-negative, got {delta_raw}")
    delta_q = _require_number(result["delta_q"], "blunder.delta_q")
    if not -1.0 <= delta_q <= 1.0:
        raise ContractError(f"blunder.delta_q: {delta_q} outside [-1, 1] (q is tanh-compressed)")
    if not pv:
        raise ContractError("blunder.pv: a full Blunder result needs a principal variation")
    severity = result["severity"]
    if severity not in SEVERITIES:
        raise ContractError(f"blunder.severity: {severity!r} not one of {list(SEVERITIES)}")
    expected = severity_for_delta(delta_raw)
    if severity != expected:
        raise ContractError(
            f"blunder.severity: {severity!r} contradicts delta_raw {delta_raw} "
            f"(thresholds 0.03/0.10 -> {expected!r})"
        )
    return {"chosen": chosen, "best": best, "delta_raw": delta_raw, "delta_q": delta_q,
            "severity": severity, "pv": pv, "coach_unavailable": False}


_VALIDATORS = {"policy": validate_policy, "coach": validate_coach, "blunder": validate_blunder}


def validate(mode: str, result: Any) -> dict:
    """Dispatch to the validator for ``mode`` (``policy``/``coach``/``blunder``)."""
    try:
        validator = _VALIDATORS[mode]
    except KeyError:
        raise ContractError(f"unknown mode {mode!r}; expected one of {sorted(_VALIDATORS)}") from None
    return validator(result)


# ---------------------------------------------------------------------------
# serialisation


def dumps(result: Mapping[str, Any], *, indent: int | None = None) -> str:
    """Serialise a validated object to JSON, refusing NaN/Infinity."""
    try:
        return json.dumps(result, allow_nan=False, indent=indent, sort_keys=False,
                          separators=(",", ":") if indent is None else None)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"result is not JSON serialisable: {exc}") from exc
