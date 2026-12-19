"""The single-action wire format used by the LIBERO Planner in RL and eval."""

import json
import math
import os
import re
from collections import Counter

THINK_END = "</think>"
FORMAT_REASONS = (
    "reasoning_only", "missing_think_end", "empty_content", "invalid_json",
    "multiple_actions", "truncation", "invalid_think_boundary", "invalid_action",
)


class PlannerFormatError(ValueError):
    def __init__(self, *reasons):
        self.reasons = tuple(reasons)
        super().__init__(", ".join(reasons))


def planner_format_mode():
    mode = os.environ.get("WIGGLE_PLANNER_FORMAT_MODE", "compat")
    if mode not in {"compat", "strict"}:
        raise ValueError(f"Unknown WIGGLE_PLANNER_FORMAT_MODE: {mode!r}")
    return mode


def planner_format_penalty():
    penalty = float(os.environ.get("WIGGLE_PLANNER_FORMAT_PENALTY", "0.25"))
    if not math.isfinite(penalty) or not 0 < penalty <= 1:
        raise ValueError("WIGGLE_PLANNER_FORMAT_PENALTY must be in (0, 1]")
    return penalty


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise PlannerFormatError("multiple_actions" if key == "action" else "invalid_json")
        obj[key] = value
    return obj


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise PlannerFormatError("invalid_json")
    return value


def _has_actions(text, count):
    """Diagnostics only: never return or execute an object found in this scan."""
    decoder = json.JSONDecoder()
    pos = 0
    while (pos := text.find("{", pos)) != -1:
        try:
            obj, pos = decoder.raw_decode(text, pos)
        except (ValueError, RecursionError):
            pos += 1
            continue
        if isinstance(obj, dict) and "action" in obj:
            count -= 1
            if not count:
                return True
    return False


def parse_planner_output(text, *, thinking, finish_reason=None, split_reasoning=None, reported_reasoning=""):
    """Return (action, formal_text, thought). split_reasoning is for compat telemetry only."""
    body = (text or "").strip()
    # These are actual Qwen terminal tokens, not arbitrary trailing text.
    for stop in ("<|endoftext|>", "<|im_end|>"):
        body = body.removesuffix(stop).rstrip()
    thought = ""
    reasons = []
    if finish_reason == "length":
        reasons.append("truncation")

    if thinking and split_reasoning is None:
        thought, end, body = body.partition(THINK_END)
        if not end:
            reasons.append("missing_think_end")
        if "<think>" in thought.lstrip().removeprefix("<think>"):
            reasons.append("invalid_think_boundary")
        thought = thought.lstrip().removeprefix("<think>").strip()
    elif split_reasoning is not None:
        thought = split_reasoning

    body = body.strip()
    if THINK_END in body or "<think>" in body:
        reasons.append("invalid_think_boundary")
    if not body:
        reasons.append("empty_content")
        if _has_actions(thought or reported_reasoning, 1):
            reasons.append("reasoning_only")
        raise PlannerFormatError(*reasons)

    fenced = re.fullmatch(r"```json\s*(.*?)\s*```", body, flags=re.DOTALL)
    doc = fenced[1] if fenced else body
    try:
        obj = json.loads(doc, object_pairs_hook=_object, parse_float=_number, parse_constant=_number)
    except PlannerFormatError as exc:
        raise PlannerFormatError(*reasons, *exc.reasons) from None
    except (ValueError, RecursionError):
        reason = "multiple_actions" if _has_actions(body, 2) else "invalid_json"
        raise PlannerFormatError(*reasons, reason) from None
    if isinstance(obj, list) and sum(isinstance(x, dict) and "action" in x for x in obj) > 1:
        reasons.append("multiple_actions")
    elif not isinstance(obj, dict) or not isinstance(obj.get("action"), str) or not obj["action"].strip():
        reasons.append("invalid_action" if isinstance(obj, dict) else "invalid_json")
    if reasons:
        raise PlannerFormatError(*reasons)
    return obj, body, thought


def count_planner_turn(counts, reasons, finish_reason, *, trainable=False, boundary_observed=True):
    counts["turns"] += 1
    counts["finish_reason_known"] += finish_reason in {"stop", "length"}
    counts["thinking_boundary_observed"] += boundary_observed
    if reasons:
        counts["invalid_turns"] += 1
        counts["trainable_errors"] += trainable
        counts.update(set(reasons))


def planner_format_metrics(by_suite, prefix):
    overall = Counter()
    for counts in by_suite.values():
        overall.update(counts)
    metrics = {}
    for suite, counts in [*by_suite.items(), ("overall", overall)]:
        turns = counts.get("turns", 0)
        known = counts.get("finish_reason_known", 0)
        for field in ("turns", "finish_reason_known", "thinking_boundary_observed", "trainable_errors", "invalid_turns",
                      "flat_groups_kept", *FORMAT_REASONS):
            metrics[f"{prefix}/{suite}/{field}"] = counts.get(field, 0)
        if turns:
            metrics[f"{prefix}/{suite}/invalid_rate"] = counts.get("invalid_turns", 0) / turns
        if known:
            metrics[f"{prefix}/{suite}/truncation_rate"] = counts.get("truncation", 0) / known
    return metrics
