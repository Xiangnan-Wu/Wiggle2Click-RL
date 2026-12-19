"""Verify Qwen selects causal_conv1d; pass --cuda on B300 for a kernel smoke test."""

import argparse
import inspect

import torch
import causal_conv1d_cuda
from causal_conv1d import causal_conv1d_fn
from transformers.models.qwen3_5 import modeling_qwen3_5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()

    fn = modeling_qwen3_5.causal_conv1d_fn
    while inspect.getclosurevars(fn).nonlocals.get("implementation") is not causal_conv1d_fn:
        fn = getattr(fn, "__wrapped__", None)
        if fn is None:
            raise RuntimeError("Qwen's causal_conv1d_fn did not select the installed package")
    print(f"Qwen selects causal_conv1d; torch={torch.__version__}; extension={causal_conv1d_cuda.__file__}")
    if not args.cuda:
        return

    if torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("Run the CUDA smoke test on B300 (sm_103)")
    torch.manual_seed(42)
    spec = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(1, 1024, 8192, **spec).transpose(1, 2).requires_grad_()
    weight = (torch.randn(8192, 4, **spec) * 0.25).requires_grad_()
    dy = torch.randn_like(x)

    def forward_backward(conv):
        y = conv(x, weight, activation="silu")
        return y, *torch.autograd.grad(y, (x, weight), dy)

    qwen = modeling_qwen3_5.causal_conv1d_fn
    reference = inspect.unwrap(qwen)
    for label, actual, expected in zip(
        ("output", "input gradient", "weight gradient"), forward_backward(qwen), forward_backward(reference)
    ):
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.05, msg=lambda m: f"{label}: {m}")
    print("B300 bf16 forward/backward matched the reference within tolerance")

    for label, conv in (("torch reference", reference), ("Qwen native CUDA", qwen)):
        for _ in range(5):
            forward_backward(conv)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(20):
            forward_backward(conv)
        end.record()
        end.synchronize()
        print(f"{label}: {begin.elapsed_time(end) / 20:.3f} ms forward+backward")


if __name__ == "__main__":
    main()
