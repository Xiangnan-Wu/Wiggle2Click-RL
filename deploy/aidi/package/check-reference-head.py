"""Verify the deployed reference dispatch and CPU-offloaded FSDP2 head."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from transformers.modeling_outputs import BaseModelOutput

from pear.models.qwen3_5.trainer.forward_with_torch_backend import ForwardWithTorchBackend
from pear.trainer.engine import PearFSDPEngine
from verl.models.transformers.qwen3_5 import forward_with_torch_backend
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead


class TinyReference(torch.nn.Module):
    config = SimpleNamespace(model_type="qwen3_5")
    forward = forward_with_torch_backend

    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(32, 64, bias=False)


def build_reference(model, forward_only=True):
    engine = object.__new__(PearFSDPEngine)
    engine.kernels = None
    engine.use_gpu_backend = False
    engine.engine_config = SimpleNamespace(forward_only=forward_only, strategy="fsdp2")
    engine.model_config = SimpleNamespace(use_fused_kernels=True, fused_kernel_options={"impl_backend": "torch"})
    with patch.object(FSDPEngineWithLMHead, "_build_module", return_value=model):
        return engine._build_module()


torch.manual_seed(7)
ref = TinyReference().eval()
forward = build_reference(ref).forward
assert forward.__func__ is ForwardWithTorchBackend.forward
assert build_reference(TinyReference(), forward_only=False).forward.__func__ is forward_with_torch_backend
print("REFERENCE_HEAD_DISPATCH_OK", flush=True)

if "LOCAL_RANK" in os.environ:
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        # Use fixed hidden states to isolate the exact head boundary.
        hidden = torch.randn(1, 8, 32, device=device, dtype=torch.bfloat16)
        ids = torch.arange(8, device=device).unsqueeze(0)
        ref.model = lambda *args, **kwargs: BaseModelOutput(last_hidden_state=hidden)
        weight = ref.lm_head.weight.detach().to(device, dtype=torch.bfloat16)
        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
        kwargs = dict(
            mesh=mesh,
            offload_policy=CPUOffloadPolicy(pin_memory=True),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
            reshard_after_forward=True,
        )
        fully_shard(ref.lm_head, **kwargs)
        fully_shard(ref, **kwargs)
        with torch.no_grad():
            assert ref.lm_head.weight.device.type == "cpu"
            for _ in range(2):
                result = ref(input_ids=ids, shift_labels=ids, temperature=0.7)
                expected = ((hidden.float() @ weight.float().t()) / 0.7).log_softmax(-1)
                torch.testing.assert_close(result.log_probs, expected.gather(-1, ids.unsqueeze(-1)).squeeze(-1))
                assert ref.lm_head.weight.device.type == "cpu"
        print(f"REFERENCE_HEAD_FSDP2_CPU_OFFLOAD_OK rank={dist.get_rank()}", flush=True)
    finally:
        dist.destroy_process_group()
