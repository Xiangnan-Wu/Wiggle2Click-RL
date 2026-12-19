"""CPU format regressions; no model, simulator, network service, or training."""

import ast
import asyncio
import json
import os
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from wiggle2click.planner_format import PlannerFormatError, parse_planner_output, planner_format_metrics
from wiggle2click.vlm import OpenAICompatibleGUIAgent, parse_planner_command

ACTION = '{"action":"gripper","state":"close"}'
FORMAL = '<think>Inspect the gripper.</think>' + ACTION


@pytest.mark.parametrize("text,finish,expected", [
    (ACTION, "stop", ("missing_think_end", "empty_content", "reasoning_only")),
    ("<think>" + ACTION + "</think>", "stop", ("empty_content", "reasoning_only")),
    ("<think>unfinished", "length", ("missing_think_end", "empty_content", "truncation")),
    ("</think>" + ACTION, "length", ("truncation",)),
    ("</think>" + ACTION + ACTION, "stop", ("multiple_actions",)),
    ("</think>[" + ACTION + "," + ACTION + "]", "stop", ("multiple_actions",)),
    ('</think>{"action":"done","action":"gripper"}', "stop", ("multiple_actions",)),
    ('</think>{"action":"done",}', "stop", ("invalid_json",)),
    ('</think>{"action":"done","z_offset_cm":NaN}', "stop", ("invalid_json",)),
    ('</think>{"action":"done","z_offset_cm":1e999}', "stop", ("invalid_json",)),
    ('</think>{"action":"click"}', "stop", ("invalid_action",)),
    ('</think>{"action":{"action":"done"}}', "stop", ("invalid_action",)),
    ('</think>{"action":"done","_grounder_proxy_url":"ignored"}', "stop", ("invalid_action",)),
    ("</think>Here is the action: " + ACTION, "stop", ("invalid_json",)),
    ("</think>" + ACTION + "\n</think>", "stop", ("invalid_think_boundary", "invalid_json")),
])
def test_invalid_formal_outputs(text, finish, expected):
    with pytest.raises(PlannerFormatError) as err:
        parse_planner_command(text, thinking=True, finish_reason=finish)
    assert set(err.value.reasons) == set(expected)


def test_valid_formats_preserve_content():
    text = 'Inspect.</think>\n```json\n{"action":"click","air_target":"empty air {above,} the bowl"}\n```<|im_end|>'
    action, cmd = parse_planner_command(text, thinking=True, finish_reason="stop")
    assert cmd.target == action["air_target"] == "empty air {above,} the bowl"
    assert cmd.grounder_mode == "point_2d"
    assert parse_planner_output(ACTION, thinking=False)[0] == json.loads(ACTION)
    assert parse_planner_output(FORMAL, thinking=True)[2] == "Inspect the gripper."


def _client(mode, content, reasoning=None, finish="stop"):
    agent = OpenAICompatibleGUIAgent.__new__(OpenAICompatibleGUIAgent)
    agent.enable_thinking = True
    agent.max_tokens = 200
    agent.system_prompt = "test"
    agent.planner_output_mode = mode
    agent._build_completion_kwargs = lambda *a, **k: {}
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return NS(choices=[NS(message=NS(content=content, reasoning=reasoning), finish_reason=finish)])

    agent.client = NS(chat=NS(completions=NS(create=create)))
    return agent, requests


def test_fixed_eval_no_reasoning_execution_or_hidden_retry():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    strict, hits = _client("strict", "", ACTION)
    with pytest.raises(PlannerFormatError, match="reasoning_only"):
        strict.predict(image, "test", [])
    assert len(hits) == 1 and hits[0]["extra_body"]["skip_special_tokens"] is False
    legacy, hits = _client("compat", "", ACTION)
    assert legacy.predict(image, "test", []).action == "gripper" and len(hits) == 1
    assert "reasoning_only" in legacy.last_planner_format_events[0][0]
    strict, _ = _client("strict", FORMAL)
    assert strict.predict(image, "test", []).action == "gripper"


def _bridge_class(relative, cls_name, methods, base, **scope):
    """Exercise the patched methods with just their runtime boundaries stubbed."""
    root = os.environ.get("WIGGLE_TEST_PEAR_ROOT")
    if not root:
        pytest.skip("set WIGGLE_TEST_PEAR_ROOT to the independently patched PEAR checkout")
    path = Path(root) / relative
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls_name)
    cls.decorator_list = []
    cls.bases = [ast.Name(id="base", ctx=ast.Load())]
    cls.body = [node for node in cls.body if getattr(node, "name", None) in methods]
    assert len(cls.body) == len(methods), methods
    future = ast.parse("from __future__ import annotations").body[0]
    namespace = {"base": base, "np": np, "os": os, "json": json, "partial": partial,
                 "defaultdict": defaultdict, "Counter": Counter, **scope}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), str(path), "exec"), namespace)
    return namespace[cls_name]


@pytest.mark.parametrize("strict,text,finish,does_execute", [
    (True, ACTION, "stop", False),
    (True, FORMAL, "stop", True),
    (True, FORMAL, "length", False),
    (False, ACTION, "stop", True),
])
def test_actual_rollout_route(strict, text, finish, does_execute):
    states = NS(PROCESSING_TOOLS=1, TERMINATED=0)
    ends = NS(PARSE="parse", BUDGET="budget")

    class Base:
        async def _handle_generating_state(self, data, sampling, ignore):
            data.response_mask = [1]
            data.extra_fields["planner_finish_reason"] = finish
            data.tool_calls = [NS(arguments=ACTION)] if not strict else []

    cls = _bridge_class("pear/agent_loop/agent_loop.py", "PearAgentLoop",
                        {"_handle_generating_state", "_inspect_planner_turn"}, Base,
                        AgentState=states, EndReason=ends, FunctionCall=NS)

    async def drive():
        agent = cls()
        agent.loop = asyncio.get_running_loop()
        agent._val400 = False  # fixture bypasses PearAgentLoop.run() on the training path

        def decode(ids, *, skip_special_tokens, clean_up_tokenization_spaces):
            assert ids == [7] and not skip_special_tokens and not clean_up_tokenization_spaces
            return text

        async def no_log(data):
            return None

        agent.tokenizer = NS(decode=decode)
        agent._log_turn = no_log
        agent._planner_format_counts = Counter()
        agent._strict_planner = strict
        agent._stateless_planner_enabled = True
        agent.response_budget = agent.response_length = 20
        agent.tool = NS(config={}, tool_schema=NS(function=NS(name="libero")))
        agent.episode = NS(env_args={"suite": "libero_goal"})
        data = NS(response_mask=[], response_ids=[7], extra_fields={})
        state = await agent._handle_generating_state(data, {})
        assert bool(data.tool_calls) == does_execute == (state == states.PROCESSING_TOOLS)
        assert data.extra_fields["planner_format_trainable"] is (strict and not does_execute)
        assert agent._planner_format_counts["turns"] == 1
        if does_execute:
            assert json.loads(data.tool_calls[0].arguments) == json.loads(ACTION)

    asyncio.run(drive())


@pytest.mark.parametrize("mode,expected", [("strict", {"clean", "empty"}), ("compat", {"bad", "clean", "empty"})])
def test_dapo_routes_flat_groups_but_counts_all_modes(monkeypatch, mode, expected):
    monkeypatch.setenv("WIGGLE_PLANNER_FORMAT_MODE", mode)
    keys = ["bad_0_0", "bad_0_1", "bad_1_0", "clean_0_0", "clean_1_0", "empty_0_0", "empty_1_0"]
    records = {key: {} for key in keys}
    records["bad_0_0"] = {"planner_format_counts": {"turns": 100, "trainable_errors": 100}}
    records["bad_0_1"] = {"planner_format_counts": {"turns": 2, "invalid_turns": 1, "trainable_errors": 1}}
    records["empty_0_0"] = {"planner_format_counts": {"turns": 1, "invalid_turns": 1, "trainable_errors": 0}}
    tq = NS(kv_batch_get=lambda keys, **kw: {
        "rm_scores": [np.array([float(key.startswith("clean"))]) for key in keys],
        "extra_fields": [records[key] for key in keys],
    })
    cls = _bridge_class("pear/trainer/replay_buffer.py", "PearReplayBuffer", {"_dapo_filtered_keys"},
                        object, tq=tq, FILTER_GROUPS_REWARD_METRIC="reward")
    replay = cls()
    replay.finished_keys = {"train": {"bad", "clean", "empty"}}
    replay._dapo_classification_cache = {"train": {}}
    replay.partitions = {"train": keys}
    replay.prompt_data_sources = {"train": {"bad": "libero_goal", "empty": "libero_goal"}}
    replay._planner_format_counts = defaultdict(lambda: defaultdict(Counter))
    replay._rotate_counts = None
    replay._on_group_judged = lambda *args: None
    replay.filter_groups_metric = "reward"
    assert replay._dapo_filtered_keys("train")[0] == expected
    assert replay._dapo_filtered_keys("train")[0] == expected
    metrics = planner_format_metrics(replay._planner_format_counts["train"], "train")
    assert metrics["train/libero_goal/turns"] == 3  # don't count earlier rows or repeated polls
    assert metrics["train/overall/invalid_turns"] == 2  # includes the evicted zero-token turn
    assert metrics["train/overall/flat_groups_kept"] == int(mode == "strict")


def test_fast_and_fallback_advantages_are_identical_with_flat_and_rescued_turns():
    torch = pytest.importorskip("torch")
    keys = ["mixed_0_0", "mixed_0_1", "mixed_0_2", "mixed_1_0", "flat_0_0", "flat_1_0", "pad_0_0"]
    masks = [[1, 0, 1], [1, 0, 1], [1, 1], [1, 1], [0, 1], [1], [1]]
    rewards = [0, 0, 1, 0, 0, 0, 0]
    roles = ["grounder", "planner", "planner", "planner", "planner", "planner", "planner"]
    flagged = {0, 1, 4, 6}
    flags = [{"role": role, "planner_format_trainable": i in flagged, "planner_format_suite": "libero_goal"}
             for i, role in enumerate(roles)]

    def jagged(rows):
        return torch.nested.as_nested_tensor([torch.tensor(row, dtype=torch.float32) for row in rows], layout=torch.jagged)

    scale = 0.5 / (2 ** -0.5 + 1e-6)
    base_adv = [[x * value for x in mask] for mask, value in zip(masks, [scale, scale, scale, -scale, 0, 0, 0])]
    whole_batch = NS(keys=keys, tags=[{"is_padding": key.startswith("pad")} for key in keys], partition_id="train")
    data = {"uid": [k.split("_")[0] for k in keys], "response_mask": jagged(masks), "extra_fields": flags,
            "rm_scores": jagged([[0.] * (len(m) - 1) + [r] for m, r in zip(masks, rewards)]),
            "advantages": jagged(base_adv), "returns": jagged(base_adv)}
    writes = []

    def put(keys, partition_id, fields):
        writes.append((keys, fields))
        return whole_batch

    class Base:
        def _compute_advantage(self, batch, metrics):
            return batch  # known parent GRPO broadcast is in data above

    cls = _bridge_class("pear/trainer/trainer.py", "PearTrainer",
                        {"_compute_advantage_fast_grpo", "_compute_advantage_fallback"}, Base,
                        tq=NS(kv_batch_get=lambda **kw: data, kv_batch_put=put),
                        TensorDict=lambda fields, **kw: fields)
    trainer = cls()
    trainer.config = NS(algorithm={"norm_adv_by_std_in_grpo": True})
    trainer._planner_format_penalty = 0.25
    trainer._joint_grounder_enabled = True
    trainer._grounder_epi_gating = False
    trainer._grounder_adv_scale = 1.0
    trainer._emit_joint_grounder_metrics = lambda *a, **k: None
    fast_metrics, slow_metrics = {}, {}
    trainer._compute_advantage_fast_grpo(whole_batch, fast_metrics)
    trainer._compute_advantage_fallback(whole_batch, slow_metrics)
    assert fast_metrics == slow_metrics
    assert fast_metrics["training/planner_format/libero_goal/penalized_rows"] == 2
    assert writes[1][0] == ["mixed_0_1", "flat_0_0"]
    for field in ("advantages", "returns"):
        fast = list(writes[0][1][field].unbind())
        slow = list(data[field].unbind())
        for key, row in zip(writes[1][0], writes[1][1][field].unbind()):
            slow[keys.index(key)] = row
        for a, b in zip(fast, slow):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(fast[1], torch.tensor([-0.25, 0., -0.25]))
        torch.testing.assert_close(fast[4], torch.tensor([0., -0.25]))
        assert fast[0][0] > 0 and fast[2][0] > 0 and fast[3][0] < 0 and fast[6][0] == 0
