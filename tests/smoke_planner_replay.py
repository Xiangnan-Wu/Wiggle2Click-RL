"""Ray FSDP2 workers: synthetic RL, real Planner images/targets, tiny Qwen3.5 with full vocabulary."""

import math
import os
import sys
from pathlib import Path

import ray
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from verl.experimental.separation.engine_workers import DetachActorWorker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


class SmokeWorker(DetachActorWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def smoke(self, plans):
        assert self.role == "ref"
        self.init_model()  # Reference first, before an actor can register PEAR.
        assert type(self.ref.engine).__name__ == "PearFSDPEngine", type(self.ref.engine)
        actor = DetachActorWorker(self.config, role="actor")
        actor.init_model()
        assert type(actor.actor.engine).__name__ == "PearFSDPEngine"
        assert actor.actor.engine.support_fused_score_centering

        # All SP peers see the same tokens, while different DP replicas see distinct completions.
        import torch.distributed as dist
        dp_rank = actor.actor.engine.get_data_parallel_rank()
        dp = actor.actor.engine.get_data_parallel_size()
        sp = actor.actor.engine.ulysses_sequence_parallel_size
        assert (dp, sp) in ((2, 1), (1, 4))
        ids = torch.tensor([[10, 11, 12, 13 + dp_rank, 15, 16, 17, 18]])
        data = TensorDict(
            {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "position_ids": torch.arange(ids.size(-1)).unsqueeze(0),
                "prompts": ids[:, :3],
                "responses": ids[:, 3:],
                "response_mask": torch.ones_like(ids[:, 3:]),
                "rollout_topk_ids": torch.stack((torch.full_like(ids, 5), torch.full_like(ids, 6)), -1),
                "rollout_topk_log_probs": torch.full((*ids.shape, 2), -math.log(248320)),
            },
            batch_size=[1],
        )
        data = left_right_2_no_padding(data)
        tu.assign_non_tensor(data, calculate_entropy=False, compute_loss=False, temperature=1.0)
        ref_out = self.compute_ref_log_prob(data.clone())
        old_out = actor.compute_log_prob(data.clone())
        ref_logp = no_padding_2_padding(ref_out["log_probs"], data)
        old_logp = no_padding_2_padding(old_out["log_probs"], data) if old_out is not None else torch.zeros_like(ref_logp)
        if sp > 1:
            synced = old_logp.cuda()
            dist.broadcast(synced, 0)
            old_logp = synced.cpu()
        assert ref_logp.shape == old_logp.shape == (1, 5)
        assert torch.isfinite(ref_logp).all() and torch.isfinite(old_logp).all()

        data["ref_log_prob"] = ref_logp
        data["old_log_probs"] = old_logp
        data["advantages"] = torch.full_like(ref_logp, 1.0 if dp_rank == 0 else -1.0)
        tu.assign_non_tensor(
            data, score_centering=True, global_batch_size=dp, mini_batch_size=dp,
            epochs=1, seed=42, dataloader_kwargs={"shuffle": False},
        )
        engine = actor.actor.engine
        weight = engine.module.lm_head.weight
        before = weight.to_local().detach().cpu().clone()
        assert engine.model_config.processor is not None
        norms, updates, log = [], [], []
        original_forward = engine.forward_step
        original_step = engine.optimizer_step
        original_lr = engine.lr_scheduler_step
        def forward(*args, **kwargs):
            if "answer_mask" in args[0] and not norms:
                norms.append(weight.grad.to_local().float().clone())
            return original_forward(*args, **kwargs)
        def step():
            if norms:
                delta_grad = (weight.grad.to_local().float() - norms.pop()).norm().item()
                assert math.isfinite(delta_grad) and delta_grad > 0, delta_grad
                log.append({"replay_grad_norm_local": delta_grad})
            updates.append("optimizer")
            return original_step()
        def lr():
            updates.append("scheduler")
            return original_lr()
        engine.forward_step = forward
        engine.optimizer_step = step
        engine.lr_scheduler_step = lr
        for i, plan in enumerate(plans, 1):
            batch = data.clone()
            tu.assign_non_tensor(batch, planner_replay_plan=plan, epochs=i)
            out = actor.update_actor(batch)
            if sp > 1:
                values = [tu.get(out, "metrics") if out is not None else None]
                dist.broadcast_object_list(values, 0)
                metrics = values[0]
            else:
                metrics = tu.get(out, "metrics")
            stats = {k: float(torch.as_tensor(v).float().mean()) for k,v in metrics.items() if k.startswith("replay/")}
            assert len(stats) == 10 and stats["replay/sample_count"] == 16 and stats["replay/valid_tokens"] > 0
            assert all(stats["replay/" + k + "_count"] == 4 for k in ("angle", "wrist", "normal", "context"))
            assert math.isclose(stats["replay/weighted_loss"], 0.01 * stats["replay/loss"], rel_tol=1e-5)
            assert len(log) == i
            log[-1].update(stats)
        assert updates == ["optimizer", "scheduler", "optimizer", "optimizer", "scheduler"], updates
        after = engine.module.lm_head.weight.to_local().detach().cpu()
        delta = (after - before).abs().max().item()
        assert delta > 0 and math.isfinite(delta), delta
        opt_steps = [int(state["step"].item()) for state in engine.optimizer.state.values() if "step" in state]
        assert opt_steps and set(opt_steps) == {3}, opt_steps
        assert "actor/sc_train_head_mass" in metrics and "kl_loss" in metrics, list(metrics)
        grad_norm = max(float(v) for v in metrics["grad_norm"])
        assert grad_norm > 0 and math.isfinite(grad_norm), grad_norm
        return {
            "rank": self.rank, "replay": log, "calls": updates, "reference": list(ref_logp.shape), "gradient_norm": grad_norm,
            "adamw_steps": sorted(set(opt_steps)), "lm_head_max_parameter_delta": delta,
        }


def main(source, scratch):
    # This is Hydra's resolved production config, as printed by the actual recipe.
    _, marker, yaml = Path(source).read_text().partition("\nmodel_engine:")
    assert marker, "No resolved Hydra config in the launch log"
    config = OmegaConf.create("model_engine:" + yaml)
    cfg = config.actor_rollout_ref
    sp = int(os.getenv("WIGGLE_SMOKE_SP", "1"))
    assert sp in (1, 4)
    world = max(2, sp)
    model_path = Path(scratch) / f"tiny-qwen35-sp{sp}"
    if not (model_path / "model.safetensors").exists():
        torch.manual_seed(42)
        tiny = Qwen3_5Config(
            text_config=dict(
                vocab_size=248320, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"], num_attention_heads=4,
                num_key_value_heads=4, head_dim=32, linear_num_key_heads=4, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16,
                bos_token_id=1, eos_token_id=2, pad_token_id=0,
            ),
            vision_config=dict(depth=1, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=128),
            image_token_id=248056, video_token_id=248057, vision_start_token_id=248053, vision_end_token_id=248054,
        )
        Qwen3_5ForConditionalGeneration(tiny).save_pretrained(model_path)
    cfg.model.load_tokenizer = True
    cfg.model.tokenizer_path = os.environ["MODEL"]
    cfg.model.path = str(model_path)
    cfg.model.override_config.attn_implementation = "sdpa"
    cfg.model.use_liger = False
    cfg.model.enable_gradient_checkpointing = False
    for role in (cfg.actor, cfg.ref):
        role.ulysses_sequence_parallel_size = 1
        role.fsdp_config.ulysses_sequence_parallel_size = 1
        role.fsdp_config.fsdp_size = world
        role.fsdp_config.use_torch_compile = False
    cfg.actor.fsdp_config.ulysses_sequence_parallel_size = sp
    cfg.actor.fsdp_config.use_gpu_backend = False  # 5090 portability only; keep PEAR's fused score-centering head.
    cfg.actor.optim.total_training_steps = 3
    cfg.actor.optim.lr_warmup_steps = 0
    cfg.rollout.checkpoint_engine.backend = "naive"
    cfg.rollout.checkpoint_engine.custom_backend_module = None
    from wiggle2click.planner_replay import Config, PlannerIndex
    env = {k: v for k, v in config.ray_kwargs.ray_init.runtime_env.env_vars.items() if k.startswith("WIGGLE_REPLAY_")}
    assert len(env) == 7, env
    os.environ.update(env)
    index = PlannerIndex(Config.read())
    plans = [index.plan(i) for i in (1, 2)]
    ray.init(runtime_env={"env_vars": env}, address="local", num_cpus=world * 3, num_gpus=world, include_dashboard=False,
             _temp_dir=os.environ["WIGGLE_SMOKE_RAY_TMP"])
    try:
        group = RayWorkerGroup(
            resource_pool=RayResourcePool([world], max_colocate_count=2),
            ray_cls_with_init=RayClassWithInitArgs(ray.remote(SmokeWorker), cfg, "ref"),
        )
        results = group.smoke(plans)
        assert len(results) == world, results
        for a, b in zip(results[0]["replay"], results[1]["replay"]):
            assert a["replay/loss"] == b["replay/loss"]
        print("WIGGLE_REAL_RAY_UPDATE_OK", results, flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main(*sys.argv[1:])
