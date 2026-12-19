"""Training-only credit for the V1 stateless Planner and joint Grounder."""
from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class CreditOptions:
    length: bool = False
    format: bool = False
    stage: bool = False
    pairs: bool = False
    prefix_scale: float = 0.30

    def __post_init__(self):
        if not 0 <= self.prefix_scale <= 1:
            raise ValueError("WIGGLE_V2_PREFIX_SCALE must be in [0, 1]")

    @classmethod
    def read(cls):
        def flag(name):
            value = os.getenv("WIGGLE_V2_" + name, "0")
            if value not in ("0", "1"):
                raise ValueError(f"WIGGLE_V2_{name} must be 0 or 1")
            return value == "1"

        return cls(flag("LENGTH"), flag("FORMAT"), flag("STAGE"), flag("PAIRS"),
                   float(os.getenv("WIGGLE_V2_PREFIX_SCALE", "0.30")))

    @property
    def planner(self):
        return self.length or self.format or self.stage


def goal_snapshot(raw_env, success):
    """Return conjunct truth values in BDDL order. Never infer progress from text."""
    try:
        env = raw_env.env
        goals = env.parsed_problem["goal_state"]
        if not isinstance(goals, (list, tuple)) or not goals:
            return None
        if len(goals) == 1:
            return ()
        values = []
        for atom in goals:
            if (not isinstance(atom, (list, tuple)) or len(atom) < 2
                    or not all(isinstance(part, str) for part in atom)):
                return None
            value = env._eval_predicate(atom)
            # LIBERO can return numpy.bool_ as well as bool.
            if not isinstance(value, bool) and getattr(getattr(value, "dtype", None), "kind", None) != "b":
                return None
            values.append(bool(value))
        if all(values) != bool(success):
            return None
        return tuple(values)
    except Exception:
        # Optional simulator introspection must never change the environment reward.
        return None


def stage_summary(trace, turns, success):
    """Consume reset + post-action snapshots. Only send a verified boundary to TQ."""
    if (len(trace) != turns + 1 or not trace or any(x is None for x in trace)
            or any(len(x) != len(trace[0]) for x in trace)):
        return "unavailable", 0
    if len(trace[0]) < 2:
        return "single", 0
    if any(all(x) for x in trace[:-1]) or all(trace[-1]) != bool(success):
        return "unavailable", 0
    if success:
        return "success", 0
    end = 0
    for states in zip(*trace):
        if states[0] or not states[-1]:
            continue
        first = states.index(True)
        if first < turns and all(states[first:]):
            end = max(end, first)
    return ("partial" if end else "none"), end


class PairBuffer:
    """Bounded temporal thinning, keeping both views of each retained pair.

    Within a turn the client waits for both requests before the next pair.
    Keep the endpoints. On overflow merge the adjacent gaps that cause the
    smallest increase in sum of squared gaps. Ties drop the older inner pair.
    """
    def __init__(self, row_limit):
        self.limit = row_limit // 2
        if self.limit < 2:
            raise ValueError("temporal pair sampling requires at least four Grounder rows")
        self.turn = 0
        self.count = 0
        self.pairs = []
        self.seen = set()
        self.pending = None
        self.incomplete = 0

    def begin(self, turn):
        self.incomplete += int(self.pending is not None)
        self.pending = None
        self.turn = turn

    def add(self, out):
        ef = out.extra_fields
        pid, tag = ef.get("pair_id"), ef.get("view_tag")
        if not pid or pid in self.seen or tag not in ("v1", "v2", "v1_held", "v2_held"):
            return
        key = pid, tag[2:]
        ef["v2_grounder_turn"] = self.turn
        if self.pending is None or self.pending[0] != key:
            self.incomplete += int(self.pending is not None)
            self.pending = key, tag[:2], out
            return
        _, side, first = self.pending
        if side == tag[:2]:
            return
        self.pending = None
        self.seen.add(pid)
        self.count += 1
        left, right = (first, out) if side == "v1" else (out, first)
        for view in (left, right):
            view.extra_fields["v2_pair_index"] = self.count
        self.pairs.append((self.count, left, right))
        if len(self.pairs) > self.limit:
            # Turn distance dominates, ordinal distinguishes multiple pairs in a turn.
            times = [a.extra_fields["v2_grounder_turn"] + i / (self.count + 1)
                     for i, a, _ in self.pairs]
            drop = min(range(1, len(times) - 1),
                       key=lambda i: (times[i] - times[i - 1]) * (times[i + 1] - times[i]))
            del self.pairs[drop]

    def outputs(self):
        return [view for _, a, b in self.pairs for view in (a, b)]

    def stats(self):
        return {"complete": self.count, "kept": len(self.pairs),
                "incomplete": self.incomplete + int(self.pending is not None),
                "after_prefix": sum(i > self.limit for i, _, _ in self.pairs)}


def planner_credit(parsed, uids, fields, tokens, session_adv, penalty, opts, metrics):
    """Compute Planner overrides by row index after outcome normalization.

    No changes to group rewards, the KL term, replay or Grounder advantages.
    The caller supplies the exact response_mask sums used by PEAR.
    """
    rows = defaultdict(list)
    grouped = defaultdict(list)
    lengths = {}
    stats = defaultdict(float)
    for i, (pad, session, _) in enumerate(parsed):
        if pad:
            continue
        ef = getattr(fields[i], "data", fields[i])
        if not isinstance(ef, dict) or ef.get("role") not in ("grounder", "planner"):
            raise ValueError("V2 requires stateless Planner and explicit role metadata")
        if ef["role"] == "planner":
            rows[session].append((i, ef))

    for session, items in rows.items():
        length = sum(tokens[i] for i, _ in items)
        lengths[session] = length
        if length:
            grouped[uids[items[0][0]]].append(length)
    means = {uid: sum(ls) / len(ls) for uid, ls in grouped.items()}

    result = {}
    weights = []
    for session, items in rows.items():
        final_i, final = max(items, key=lambda item: parsed[item[0]][2])
        weight = 1.0
        if lengths[session] and opts.length:
            raw = math.sqrt(means[uids[final_i]] / lengths[session])
            weight = min(1.5, max(0.75, raw))
            stats["length_clipped"] += int(weight != raw)
        weights.append(weight)
        adv = session_adv[session]
        end = 0
        if opts.stage:
            status = final.get("v2_stage_status", "unavailable")
            if status not in ("partial", "none", "success", "single"):
                status = "unavailable"
            if status == "partial":
                boundary = final.get("v2_stage_end")
                turns = [ef.get("planner_turn") for _, ef in items]
                if (type(boundary) is int and 0 < boundary < len(items)
                        and all(type(t) is int for t in turns)
                        and sorted(turns) == list(range(1, len(items) + 1))
                        and final.get("planner_turn") == len(items)
                        and final.get("v2_stage_failed") is True):
                    end = boundary
                else:
                    status = "unavailable"
            stats["stage_" + status] += 1
        if opts.pairs:
            pair_stats = final.get("v2_pairs")
            if pair_stats is None:
                stats["pairs_missing"] += 1
            else:
                for key in ("complete", "kept", "incomplete", "after_prefix"):
                    stats["pairs_" + key] += pair_stats[key]
        for i, ef in items:
            n = tokens[i]
            if not n:
                result[i] = 0.0
                continue
            value = adv * weight
            invalid = penalty and ef.get("planner_format_trainable") is True
            original = -penalty if invalid else adv
            if invalid:
                value = min(value, adv, -penalty) if opts.format else -penalty
                stats["format_stronger"] += int(value < -penalty)
            elif end and ef["planner_turn"] <= end and value < 0:
                stats["stage_removed_neg"] += -value * n * (1 - opts.prefix_scale)
                value *= opts.prefix_scale
                stats["stage_scaled_rows"] += 1
            result[i] = value
            for label, score in (("before", original), ("after", value)):
                stats[label + "_neg"] += max(0.0, -score) * n
                stats[label + "_mass"] += abs(score) * n
    previous_neg = stats["after_neg"] + stats["stage_removed_neg"]
    stats["stage_removed_neg_share"] = stats["stage_removed_neg"] / max(1e-12, previous_neg)
    stats["prefix_scale"] = opts.prefix_scale
    stats["sessions"] = len(weights)
    stats["weight_min"] = min(weights, default=1.0)
    stats["weight_max"] = max(weights, default=1.0)
    for name in ("before", "after"):
        stats[name + "_neg_share"] = stats[name + "_neg"] / max(1e-12, stats[name + "_mass"])
    for name in ("length_clipped", "format_stronger", "stage_scaled_rows", "stage_partial",
                 "stage_unavailable", "pairs_after_prefix", "pairs_missing"):
        stats.setdefault(name, 0)
    metrics.update({"training/v2/" + k: v for k, v in stats.items()})
    return result
