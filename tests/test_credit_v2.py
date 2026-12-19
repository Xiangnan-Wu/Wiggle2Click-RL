"""V2 invariants, including the PEAR paths when WIGGLE_TEST_PEAR_ROOT is set."""
import ast
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from wiggle2click.credit_v2 import CreditOptions, PairBuffer, goal_snapshot, planner_credit, stage_summary


def test_switches(monkeypatch):
    for name in ("PAIRS", "LENGTH", "STAGE", "FORMAT", "PREFIX_SCALE"):
        monkeypatch.delenv("WIGGLE_V2_" + name, raising=False)
    assert CreditOptions.read() == CreditOptions()
    monkeypatch.setenv("WIGGLE_V2_PAIRS", "1")
    assert not CreditOptions.read().planner
    monkeypatch.setenv("WIGGLE_V2_STAGE", "bad")
    with pytest.raises(ValueError):
        CreditOptions.read()


def test_exact_predicates():
    goals = [["On", "a", "b"], ["Open", "c"]]
    base = NS(parsed_problem={"goal_state": goals}, _eval_predicate=lambda x: x[0] == "On")
    env = NS(env=base)
    assert goal_snapshot(env, False) == (True, False)
    assert goal_snapshot(env, True) is None
    assert goal_snapshot(object(), False) is None
    base._eval_predicate = lambda x: "true"
    assert goal_snapshot(env, False) is None
    base._eval_predicate = lambda x: 1 / 0
    assert goal_snapshot(env, False) is None
    goals.pop()
    assert goal_snapshot(env, False) == ()


F = (False, False)
A = (True, False)
B = (False, True)
AB = (True, True)


@pytest.mark.parametrize("trace,success,status,end", [
    ([F, F, A, A, A], False, "partial", 2),
    ([F, B, B], False, "partial", 1),
    ([F, A, AB], True, "success", 0),
    ([F, A, F], False, "none", 0),
    ([F, A, F, A, A], False, "none", 0),
    ([A, A, A], False, "none", 0),
    ([F, F, A], False, "none", 0),
    ([F, AB, A], False, "unavailable", 0),
    ([F, None, A], False, "unavailable", 0),
    ([F, (True,), A], False, "unavailable", 0),
    ([F, A, A], True, "unavailable", 0),
    ([(), (), ()], False, "single", 0),
])
def test_stages(trace, success, status, end):
    assert stage_summary(trace, len(trace) - 1, success) == (status, end)
    assert stage_summary(trace, len(trace), success) == ("unavailable", 0)


def test_group_lengths_and_stage():
    # Grounder, a pad with a clashing session, out-of-order Planner turns, another group.
    parsed = [(False, "x", 0), (True, "x", 7), (False, "x", 3), (False, "x", 1),
              (False, "x", 2), (False, "y", 0), (False, "z", 0)]
    fields = [{"role": "grounder"}, None] + [dict(role="planner", planner_turn=t) for t in (3, 1, 2, 1, 1)]
    fields[2].update(v2_stage_status="partial", v2_stage_end=2, v2_stage_failed=True)
    fields[4]["planner_format_trainable"] = True
    metrics = {}

    def run(opts):
        return planner_credit(parsed, ["g"] * 6 + ["h"], fields, [999, 999, 40, 20, 30, 10, 100],
                              dict(x=-1, y=1, z=0.5), 0.25, opts, metrics)

    assert run(CreditOptions()) == {2: -1, 3: -1, 4: -0.25, 5: 1, 6: 0.5}
    assert run(CreditOptions(stage=True)) == {2: -1, 3: -0.3, 4: -0.25, 5: 1, 6: 0.5}
    assert run(CreditOptions(True, True, True)) == pytest.approx({2: -0.75, 3: -0.225, 4: -1, 5: 1.5, 6: 0.5})
    assert metrics["training/v2/stage_scaled_rows"] == 1
    assert metrics["training/v2/format_stronger"] == 1
    assert run(CreditOptions(stage=True, prefix_scale=0))[3] == 0
    assert run(CreditOptions(stage=True, prefix_scale=1))[3] == -1
    with pytest.raises(ValueError):
        CreditOptions(stage=True, prefix_scale=-0.1)
    fields[2]["v2_stage_failed"] = False
    assert run(CreditOptions(stage=True))[3] == -1
    fields[2]["v2_stage_failed"] = True
    fields[3]["planner_turn"] = 2
    assert run(CreditOptions(stage=True))[3] == -1


def test_empty_and_invalid():
    fields = [dict(role="planner", planner_format_trainable=True) for _ in range(4)]
    parsed = [(False, s, 0) for s in "abcd"]
    result = planner_credit(parsed, ["g"] * 4, fields, [3, 3, 3, 0], dict(a=1, b=-2, c=0, d=2),
                            0.25, CreditOptions(length=True, format=True), {})
    assert result == {0: -0.25, 1: -2, 2: -0.25, 3: 0.0}


def view(i, tag):
    return NS(extra_fields={"pair_id": str(i), "view_tag": tag, "response_topk_ids": [i]})


def test_pairs():
    buf = PairBuffer(12)
    for i in range(1, 25):
        buf.begin(i)
        held = "_held" if i % 2 else ""
        buf.add(view(i, "v2" + held))
        buf.add(view(i, "v2" + held))
        buf.add(view(i, "v1" + held))
        assert len(buf.outputs()) == min(i, 6) * 2
    rows = [o.extra_fields for o in buf.outputs()]
    turns = [r["v2_grounder_turn"] for r in rows[::2]]
    assert turns[0] == 1 and turns[-1] == 24
    assert any(9 <= t <= 16 for t in turns)
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair_id"] == b["pair_id"]
        assert a["view_tag"].replace("v1", "v2") == b["view_tag"]
        assert a["response_topk_ids"] == b["response_topk_ids"]
    assert buf.stats()["after_prefix"] > 0


def test_missing_and_mixed_pair_views():
    buf = PairBuffer(12)
    buf.begin(1)
    buf.add(view(1, "v1"))
    buf.add(view(1, "v2_held"))
    buf.add(view(2, "v1"))
    buf.begin(2)
    buf.add(view(2, "v2"))
    assert buf.outputs() == [] and buf.stats()["incomplete"] > 0


def runtime_class(relative, name, methods, base=object, **scope):
    if "WIGGLE_TEST_PEAR_ROOT" not in os.environ:
        pytest.skip("requires patched PEAR source tree")
    path = Path(os.environ["WIGGLE_TEST_PEAR_ROOT"]) / relative
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.decorator_list = []
    cls.body = [n for n in cls.body if getattr(n, "name", None) in methods]
    assert len(cls.body) == len(methods)
    scope.update(os=os, Base=base, json=json)
    module = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope[name]


def test_proxy_feedback_and_validation(monkeypatch):
    monkeypatch.setenv("WIGGLE_V2_PAIRS", "1")
    cls = runtime_class("pear/agent_loop/grounder_proxy.py", "JointGrounderProxy",
                        {"register_episode", "clear_episode", "begin_turn", "pop_episode",
                         "_handle_epipolar_feedback"}, web=NS(json_response=lambda x: x))
    proxy = cls()
    proxy._episodes = {}
    proxy.max_subtrajs_per_ep = 12
    proxy.register_episode("val", record=False, validation=True)
    assert "pairs" not in proxy._episodes["val"]
    proxy.register_episode("train")
    proxy.begin_turn("train", 2)
    ep = proxy._episodes["train"]
    for tag in ["v2", "v1"]:
        ep["pairs"].add(view(1, tag))
    ep["outputs"] = ep["pairs"].outputs()

    async def feedback():
        return dict(episode_uid="train", pair_id="1", epipolar_residual=0.3, epipolar_consistent=False)

    resp = asyncio.run(proxy._handle_epipolar_feedback(NS(json=feedback)))
    assert resp["tagged"] == 2
    stats = {}
    rows = proxy.pop_episode("train", stats)
    assert stats["complete"] == stats["kept"] == 1
    assert all(row.extra_fields["epipolar_residual"] == 0.3 for row in rows)
    proxy.register_episode("train")
    proxy.clear_episode("train")
    assert not proxy.pop_episode("train")


def test_trainer_v2_fast_fallback(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("WIGGLE_V2_PREFIX_SCALE", "0.30")
    for name in ("FORMAT", "LENGTH", "STAGE", "PAIRS"):
        monkeypatch.setenv("WIGGLE_V2_" + name, "1")
    keys = ["g_0_0", "g_0_1", "g_0_2", "g_0_3", "g_1_0", "g_0_9"]
    batch = NS(keys=keys, tags=[{}] * 5 + [dict(is_padding=True)], partition_id="train")
    flags = [{"role": "grounder"}] + [dict(role="planner", planner_turn=t) for t in [1, 2, 3, 1, 4]]
    flags[2]["planner_format_trainable"] = True
    flags[3].update(v2_stage_status="partial", v2_stage_end=1, v2_stage_failed=True)
    masks = [[1], [1, 0, 1], [1, 1], [1, 1], [1], [1]]
    a = 0.5 / (2 ** -0.5 + 1e-6)

    def jagged(values):
        return torch.nested.as_nested_tensor([torch.tensor(row, dtype=torch.float32) for row in values],
                                             layout=torch.jagged)

    orig = jagged([[x * adv for x in mask] for mask, adv in zip(masks, [-a] * 4 + [a, 0])])
    data = dict(advantages=orig, returns=orig, response_mask=jagged(masks), uid=["g"] * len(keys),
                extra_fields=flags, rm_scores=jagged([[0], [0], [0], [0], [1], [1]]))
    writes = []
    queue = NS(kv_batch_get=lambda **kw: data, kv_batch_put=lambda **kw: writes.append(kw))

    class Parent:
        def _compute_advantage(self, batch, metrics):
            return batch

    cls = runtime_class("pear/trainer/trainer.py", "PearTrainer",
                        {"_compute_advantage_fast_grpo", "_compute_advantage_fallback"}, Parent,
                        tq=queue, TensorDict=lambda x, **kw: x)
    trainer = cls()
    trainer._joint_grounder_enabled = True
    trainer._grounder_epi_gating = False
    trainer._grounder_adv_scale = 1.0
    trainer._planner_format_penalty = 0.25
    trainer._emit_joint_grounder_metrics = lambda *a, **kw: None
    trainer.config = NS(algorithm={})
    trainer._compute_advantage_fast_grpo(batch, {})
    trainer._compute_advantage_fallback(batch, {})
    for field in ("advantages", "returns"):
        fast = list(writes[0]["fields"][field].unbind())
        slow = list(orig.unbind())
        for key, row in zip(writes[1]["keys"], writes[1]["fields"][field].unbind()):
            slow[keys.index(key)] = row
        for x, y in zip(fast, slow):
            torch.testing.assert_close(x, y)
        assert fast[1][1].item() == fast[5][0].item() == 0
        assert fast[1][0].item() == pytest.approx(0.3 * fast[3][0].item())
        assert fast[0][0].item() == pytest.approx(-a)
        assert fast[2][0].item() == pytest.approx(-a)


def test_environment_boundary_is_train_only():
    cls = runtime_class("pear/envs/wiggle_libero/env.py", "WiggleLiberoEnv", {"step"},
                        WiggleToClickAgent=NS(format_action_summary=lambda _: "act"))
    env = cls()
    env.instruction = "put A and B on the plate"
    env.max_turns = 4
    env._last_click_v1 = env._epipolar_line_v2 = None
    env._decode_action = lambda x: NS(**x)
    env._resolved_cmd_summary = lambda cmd: vars(cmd)
    env._grounding_time_s = lambda cmd: 0
    env._render_result_images = lambda batch: []
    env.env = NS(is_success=lambda: False, read_cameras=lambda: [])
    outcome = NS(message="ok", epipolar_rejected=False, reprobe_count=0, steps_taken=1)
    env.agent = NS(tracker=NS(update=lambda batch: None),
                   format_cursor_and_gripper_text=lambda *args, **kwargs: "",
                   step_turn=lambda *args, **kwargs: (outcome, None, None, False, None))
    calls = []

    def evaluate(atom):
        calls.append(env.turn_idx)
        return atom[1] == "a" and env.turn_idx >= 2

    env.raw_env = NS(env=NS(parsed_problem={"goal_state": [["on", "a", "plate"], ["on", "b", "plate"]]},
                            _eval_predicate=evaluate))
    for probe in (True, False):
        calls.clear()
        env.history = []
        env.turn_idx = 0
        env._last_batch = []
        for i in range(1, 5):
            out = env.step({"action": "gripper", "_grounder_stage_probe": probe})
            assert out["actions"] == [{"action": "gripper"}]
            assert out["rewards"] == [0.0]
            assert "_v2_boundary" not in out["state"]
            if probe and i == 4:
                assert out["_v2_boundary"] == ("partial", 2, 4)
            else:
                assert "_v2_boundary" not in out
        assert len(calls) == (10 if probe else 0)


def test_partial_completion_never_becomes_positive():
    rows = [(False, "s", t) for t in range(20)]
    fields = [dict(role="planner", planner_turn=t + 1) for t in range(20)]
    fields[-1].update(v2_stage_status="partial", v2_stage_end=6, v2_stage_failed=True)
    metrics = {}

    def run(adv):
        return planner_credit(rows, ["g"] * 20, fields, [10] * 20, {"s": adv}, 0.25,
                              CreditOptions(format=True, stage=True), metrics)

    assert list(run(-1).values()) == [-0.30] * 6 + [-1] * 14
    assert metrics["training/v2/stage_scaled_rows"] == 6
    assert metrics["training/v2/stage_removed_neg_share"] == pytest.approx(6 * 0.7 / 20)
    assert list(run(0).values()) == [0] * 20
    assert list(run(1).values()) == [1] * 20
    fields[5]["planner_format_trainable"] = True
    assert run(-1)[5] == -1
    assert metrics["training/v2/stage_scaled_rows"] == 5
