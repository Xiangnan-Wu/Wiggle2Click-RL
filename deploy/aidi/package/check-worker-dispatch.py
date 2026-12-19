"""Reproduce the reference-first worker dispatch without allocating GPUs."""

import os
import sys
from types import SimpleNamespace

from omegaconf import OmegaConf
from verl.experimental.separation.engine_workers import DetachActorWorker
from verl.workers.engine import EngineRegistry


def verify(model_path, external_lib):
    # The 5090 host driver cannot run the production CUDA 13 build. Check the
    # real registry's CUDA lookup without initializing CUDA or loading weights.
    os.environ["VERL_ENGINE_DEVICE"] = "cuda"
    os.environ["VERL_ENGINE_VENDOR"] = "nvidia"
    assert "pear.trainer.engine" not in sys.modules

    def check_ref_engine(config):
        assert config.engine_config.forward_only
        assert config.engine_config.strategy == "fsdp2"
        assert config.model_config.hf_config.model_type == "qwen3_5"
        assert config.model_config.use_fused_kernels
        engine = EngineRegistry.get_engine_cls(config.model_type, config.engine_config.strategy)
        expected = "PearFSDPEngine" if external_lib else "FSDPEngineWithLMHead"
        assert engine.__name__ == expected, engine
        print(f"REFERENCE_WORKER_DISPATCH_OK {external_lib=} {engine.__module__}.{engine.__name__}", flush=True)
        return SimpleNamespace(reset=lambda: None, get_dispatch_collect=lambda: {})

    worker = SimpleNamespace(
        config=OmegaConf.create({
            "model": {
                "_target_": "verl.workers.config.HFModelConfig",
                "path": model_path,
                "load_tokenizer": False,
                "external_lib": external_lib,
                "use_fused_kernels": True,
                "fused_kernel_options": {"impl_backend": "torch"},
            },
            "actor": {"ppo_mini_batch_size": 32},
            "ref": {
                "_target_": "verl.workers.config.FSDPActorConfig",
                "strategy": "fsdp2",
                "rollout_n": 8,
                "log_prob_use_dynamic_bsz": True,
                "log_prob_max_token_len_per_gpu": 69632,
                "fsdp_config": {
                    "_target_": "verl.workers.config.FSDPEngineConfig",
                    "forward_only": True,
                },
            },
        }),
        role="ref",
        ref_worker_cls=check_ref_engine,
        set_dispatch_collect=lambda **kwargs: None,
    )
    DetachActorWorker.init_model(worker)


if __name__ == "__main__":
    verify(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
