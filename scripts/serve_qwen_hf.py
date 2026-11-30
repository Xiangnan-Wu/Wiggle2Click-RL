"""Lightweight OpenAI-compatible HTTP server for local Qwen3.5 VLMs with strict per-GPU VRAM caps.

Avoids vLLM's fixed KV-cache pre-allocation failures on shared multi-tenant H100 nodes while
exposing the exact `/v1/models` and `/v1/chat/completions` API expected by `OpenAICompatibleGUIAgent`.

Example (Qwen3.5-9B split politely across GPUs 5 & 6 at <=12 GiB each):
  CUDA_VISIBLE_DEVICES=5,6 /DATA/wxn/code/Show-Harness/.venv-vllm/bin/python scripts/serve_qwen_hf.py \
      --model /DATA/wxn/checkpoints/Qwen3.5-9B --served-name qwen35-9b \
      --port 18019 --max-mem-per-gpu 12GiB
"""

from __future__ import annotations

import argparse
import base64
import io
import threading
import time
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor


class ChatRequest(BaseModel):
    model: str = "qwen35-9b"
    messages: list[dict[str, Any]]
    max_tokens: int = 512
    temperature: float = 0.0
    extra_body: dict[str, Any] | None = None
    chat_template_kwargs: dict[str, Any] | None = None


def decode_data_url_image(url: str) -> Image.Image:
    if "," in url:
        url = url.split(",", 1)[1]
    raw = base64.b64decode(url)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def create_app(model_path: str, served_name: str, max_mem_per_gpu: str, enable_thinking_default: bool) -> FastAPI:
    n_gpus = torch.cuda.device_count()
    max_memory = {i: max_mem_per_gpu for i in range(n_gpus)} if n_gpus > 0 else None
    print(f"[serve_qwen_hf] Loading {model_path} across {n_gpus} visible GPUs (cap={max_memory})...", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        trust_remote_code=True,
    ).eval()
    print(f"[serve_qwen_hf] Ready in {time.time() - t0:.1f}s! hf_device_map keys={len(getattr(model, 'hf_device_map', {}))}", flush=True)

    lock = threading.Lock()
    app = FastAPI()

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": served_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest):
        hf_messages = []
        pil_images: list[Image.Image] = []
        for msg in req.messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, str):
                hf_messages.append({"role": role, "content": [{"type": "text", "text": content}]})
            elif isinstance(content, list):
                new_items = []
                for item in content:
                    itype = item.get("type", "")
                    if itype == "text":
                        new_items.append({"type": "text", "text": item.get("text", "")})
                    elif itype == "image_url":
                        url = item.get("image_url", {}).get("url", "")
                        img = decode_data_url_image(url)
                        pil_images.append(img)
                        new_items.append({"type": "image", "image": img})
                hf_messages.append({"role": role, "content": new_items})

        ct_kwargs = req.chat_template_kwargs or {}
        if req.extra_body and "chat_template_kwargs" in req.extra_body:
            ct_kwargs = {**ct_kwargs, **req.extra_body["chat_template_kwargs"]}
        enable_thinking = bool(ct_kwargs.get("enable_thinking", enable_thinking_default))

        with lock:
            try:
                text = processor.apply_chat_template(
                    hf_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                text = processor.apply_chat_template(
                    hf_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = processor(
                text=[text],
                images=pil_images if pil_images else None,
                padding=True,
                return_tensors="pt",
            )
            first_device = next(model.parameters()).device
            inputs = {k: (v.to(first_device) if hasattr(v, "to") else v) for k, v in inputs.items()}

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(req.max_tokens),
                "do_sample": bool(req.temperature and req.temperature > 0.0),
            }
            if gen_kwargs["do_sample"]:
                gen_kwargs["temperature"] = float(req.temperature)

            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)
            prompt_len = inputs["input_ids"].shape[1]
            gen_text = processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)[0]

        return {
            "id": f"chatcmpl-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "model": served_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": gen_text},
                    "finish_reason": "stop",
                }
            ],
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-name", default="qwen35-9b")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18019)
    parser.add_argument("--max-mem-per-gpu", default="13GiB")
    parser.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()

    app = create_app(args.model, args.served_name, args.max_mem_per_gpu, args.enable_thinking)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
