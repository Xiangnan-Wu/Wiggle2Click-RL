"""Run with PEAR + its patched veRL on PYTHONPATH; point WIGGLE_REPLAY_DATA_ROOT at staged SFT4500."""
import json
import os
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from wiggle2click import planner_replay as replay


@pytest.fixture(scope="module")
def index():
    if not os.getenv("WIGGLE_REPLAY_DATA_ROOT"):
        pytest.skip("set WIGGLE_REPLAY_DATA_ROOT for frozen-data checks")
    cfg = replay.Config(Path(os.environ["WIGGLE_REPLAY_DATA_ROOT"]), 1, 16, (4, 4, 4, 4), 0.01, 42)
    return replay.PlannerIndex(cfg)


def test_frozen_schedule(index):
    pools = [set(v) for v in index.pools.values()]
    assert list(map(len, pools)) == [1468, 804, 3822, 42725]
    assert len(set.union(*pools)) == 48819  # one target rotation excluded
    assert replay.kind({"action": "rotate", "angle_deg": 0}) == "angle"
    before, after = set(index.before), set(index.after)
    assert before | after == pools[2] and len(before & after) == 7
    counts = Counter()
    checkpoint = {}
    for step in range(1, 301):
        plan = index.plan(step)
        assert index.plan(step) is None
        if step > 170:
            checkpoint[step] = plan
        rows = json.loads(plan)[1]
        assert len({(off, i) for _, off, i in rows}) == len(rows) == 16
        assert Counter(r[0] for r in rows) == dict.fromkeys(replay.KINDS, 4)
        counts.update(r[0] for r in rows)
        context = {(o, i) for k, o, i in rows if k == "context"}
        assert len(context & before) >= 2 and len(context & after) >= 2
        for dp in (1, 2, 4, 8, 16):
            shards = [replay.shard(plan, dp, r)[1] for r in range(dp)]
            assert {len(x) for x in shards} == {16 // dp}
            assert len({(o, i) for part in shards for _, o, i in part}) == 16
    assert counts == dict.fromkeys(replay.KINDS, 1200)
    resumed = replay.PlannerIndex(index.cfg)
    assert all(resumed.plan(s) == expected for s, expected in checkpoint.items())
    with pytest.raises(ValueError):
        replay.shard(checkpoint[171], 3, 0)
    resumed.cfg = replace(index.cfg, interval=3)
    assert resumed.plan(301) is None and resumed.plan(303)
    print("300_STEPS_OK", counts, "restored 171..300")


def test_images_and_supervision(index):
    from verl.utils import hf_processor
    from wiggle2click.planner_format import parse_planner_output

    processor = hf_processor(os.environ["MODEL"], trust_remote_code=True)
    cfg = index.cfg
    with (cfg.root / "planner_sft.jsonl").open("rb") as f:
        seen = set()
        for _, offset, turn in json.loads(index.plan(401))[1]:
            f.seek(offset)
            e = json.loads(f.readline())
            sample = replay.read_sample(f, cfg.root, ("", offset, turn))
            prompt = sample["prompt_messages"]
            assert prompt == [e["messages"][0], e["messages"][1 + turn * 2]]
            assert sample["assistant_content"] == e["messages"][2 + turn * 2]["content"]
            target = parse_planner_output(sample["assistant_content"], thinking=True)[0]
            td = replay.encode(sample, processor)
            ids, mask = td["input_ids"].values(), td["answer_mask"][0]
            assert td["position_ids"].values().shape == (4, len(ids))
            assert ids.eq(processor.image_token_id).any() and not ids[mask].eq(processor.image_token_id).any()
            answer = processor.tokenizer.decode(ids[mask], skip_special_tokens=False)
            assert "<|im_end|>" in answer and parse_planner_output(answer, thinking=True)[0] == target
            assert not mask[0] and mask.nonzero().numel() == len(ids) - int(mask.nonzero()[0, 0])
            seen.add(e["source"])
        print("REAL_FRAMES_AND_MASK_OK", seen)

def test_config_zero_and_off(monkeypatch):
    monkeypatch.delenv("WIGGLE_REPLAY_DATA_ROOT", raising=False)
    monkeypatch.setenv("WIGGLE_REPLAY_ENABLE", "0")
    monkeypatch.setenv("WIGGLE_REPLAY_MIX", "invalid")
    assert replay.Config.read() is None
    monkeypatch.setenv("WIGGLE_REPLAY_ENABLE", "1")
    monkeypatch.setenv("WIGGLE_REPLAY_COEF", "0.0")
    assert replay.Config.read() is None
    monkeypatch.setenv("WIGGLE_REPLAY_COEF", "0.01")
    with pytest.raises(ValueError):
        replay.Config.read()


def test_weighted_gradient(monkeypatch, tmp_path):
    # Use the real backward loop and compare with a separate dense CE oracle. Unequal answer lengths.
    torch.manual_seed(7)
    examples = []
    for i in range(16):
        x = torch.randn(4 + i, 3)
        ids = torch.randint(0, 7, (len(x),))
        mask = torch.arange(len(x)) >= 2 + i % 3
        examples.append((x, ids, mask))
    w = torch.randn(3, 7, requires_grad=True)
    rl = (w.square().mean() + 0.002 * w.sin().sum())
    oracle = torch.stack([torch.nn.functional.cross_entropy((x @ w)[:-1][m[1:]], y[1:][m[1:]])
                          for x, y, m in examples]).mean()
    expected, = torch.autograd.grad(rl + 0.01 * oracle, w, retain_graph=True)
    base, = torch.autograd.grad(rl, w)
    (tmp_path / "planner_sft.jsonl").touch()
    cfg = replay.Config(tmp_path, 1, 16, (4, 4, 4, 4), 0.01, 42)
    plan = json.dumps([1, [(replay.KINDS[i % 4], i, 0) for i in range(16)]])
    monkeypatch.setattr(replay.Config, "read", lambda: cfg)
    monkeypatch.setattr(replay, "read_sample", lambda f, root, row: row[1])
    monkeypatch.setattr(replay, "encode", lambda i, proc: {"answer_mask": examples[i][2][None], "i": i})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def forward(batch, loss_function, forward_only):
        x, ids, _ = examples[batch["i"]]
        logp = (x @ w).log_softmax(-1).gather(-1, ids.roll(-1)[:, None]).flatten()
        return loss_function({"log_probs": SimpleNamespace(values=lambda: logp)}, batch)

    for dp in (1, 2, 4):
        def collective(tensor, **kwargs):
            if tensor.numel() == 7:
                tensor[1] = 16
                tensor[3:] = 4
        monkeypatch.setattr(torch.distributed, "all_reduce", collective)
        grads = []
        for rank in range(dp):
            w.grad = base.clone()
            engine = SimpleNamespace(get_data_parallel_size=lambda: dp, get_data_parallel_rank=lambda: rank,
                                     get_data_parallel_group=lambda: None, use_remove_padding=True,
                                     model_config=SimpleNamespace(use_fused_kernels=True, processor=None),
                                     forward_step=forward)
            replay.backward(engine, plan)
            grads.append(w.grad.clone())
        actual = torch.stack(grads).mean(0)
        assert torch.isfinite(actual).all() and (actual - base).norm() > 0
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        print("GRADIENT_OK", dp, (actual - expected).abs().max().item())

def test_actor_plan_and_off_path(index):
    from omegaconf import OmegaConf
    from pear.trainer.trainer import PearTrainer

    class Batch:
        extra_info = {}
        def __len__(self):
            return 32

    seen = []
    def update_actor(batch):
        seen.append(dict(batch.extra_info))
        metrics = {"mfu": [0.25], "kl_loss": [0.3]}
        if "planner_replay_plan" in batch.extra_info:
            metrics["replay/sample_count"] = [[16, 16]]
        return {"metrics": metrics}
    cfg = OmegaConf.create({"actor_rollout_ref": {
        "actor": dict(calculate_entropy=False, entropy_coeff=0, policy_loss={}, ppo_epochs=3,
                      data_loader_seed=42, shuffle=False),
        "rollout": {"temperature": 1.0},
    }})
    trainer = SimpleNamespace(_stateless_planner_enabled=True, _joint_grounder_enabled=True, config=cfg,
                              global_steps=408, _planner_replay=None,
                              actor_rollout_wg=SimpleNamespace(update_actor=update_actor))
    batch = Batch()
    baseline = {}
    PearTrainer._update_actor(trainer, batch, baseline)
    assert baseline == {"actor/kl_loss": 0.3, "perf/mfu/actor": 0.25}
    trainer._planner_replay = index
    metrics = {}
    PearTrainer._update_actor(trainer, batch, metrics)
    assert metrics.pop("replay/sample_count") == 16 and metrics == baseline
    assert len(json.loads(seen[1].pop("planner_replay_plan"))[1]) == 16
    assert seen[0] == seen[1] == batch.extra_info
    repeat = {}
    PearTrainer._update_actor(trainer, batch, repeat)
    assert seen[2] == seen[0] and repeat == baseline


def test_online_only(monkeypatch):
    from pear.trainer import replay_buffer as rb

    buf = object.__new__(rb.PearReplayBuffer)
    buf._rotate_counts = defaultdict(lambda: defaultdict(Counter))
    buf._planner_format_counts = defaultdict(lambda: defaultdict(Counter))
    buf._group_pass_rates = defaultdict(list)
    buf.filter_groups_metric = None
    buf.finished_keys = {"train": {"u"}}
    buf.partitions = {"train": ["u_a_0", "u_a_1", "u_b_0"]}
    buf._dapo_classification_cache = {"train": {}}
    env = {"suite": "libero_10", "task_id": 3}
    records = {
        "u_a_0": {"role": "grounder"},
        "u_a_1": {"episode": {"env": env, "actions": [{"action": "rotate", "angle_deg": 0},
                                                        {"action": "click"}], "success": True}},
        "u_b_0": {"episode": {"env": env, "actions": [{"action": "rotate", "wrist_direction_v1": [1, 0]}],
                             "success": False}},
    }
    monkeypatch.setattr(rb.tq, "kv_batch_get", lambda keys, **kwargs: {
        "rm_scores": [torch.tensor([0.0]) for _ in keys], "extra_fields": [records[k] for k in keys]})
    for _ in range(2):
        buf._dapo_filtered_keys("train")
    assert buf._rotate_counts["train"][""]["episodes"] == 2
    m = buf._pass_rate_metrics("train")
    assert m["rollout/rotate_rate"] == 2 / 3
    assert m["rollout/episodes_with_rotate_rate"] == 1.0
    assert m["rollout/libero_10/task_3/success/angle_rotate_rate"] == 0.5
    assert m["rollout/libero_10/failure/wrist_rotate_rate"] == 1
    assert not buf._pass_rate_metrics("train")
