"""Run the real evaluator with recorded SFT responses. No generation or model score."""

import base64
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from eval_pure_air_1000ep_pool import _eval_one_episode
from PIL import Image

from wiggle2click.vlm import OpenAICompatibleGUIAgent


def check_harness(sft, out):
    (plan,) = map(json.loads, (sft / "planner_sft.jsonl").read_text().splitlines())
    ground = {
        r["decision_turn"]: r for r in map(json.loads, (sft / "grounder_sft.jsonl").read_text().splitlines())
    }
    expected = []
    for turn in range(plan["turns"]):
        user, answer = plan["messages"][2 * turn + 1 : 2 * turn + 3]
        expected.append(([plan["messages"][0], user], answer["content"], True))
        if turn in ground:
            question, answer = ground[turn]["messages"]
            expected.append(([question], answer["content"], False))
    calls = []
    errors = []

    def respond(**params):
        i = len(calls)
        want, answer, planner = expected[i]
        got = params["messages"]
        if params["extra_body"]["chat_template_kwargs"]["enable_thinking"] != planner:
            raise ValueError("wrong thinking mode")
        if got[:-1] != want[:-1]:
            errors.append(f"system prompt at call {i}")
        for item, ref in zip(got[-1]["content"], want[-1]["content"], strict=True):
            if ref["type"] == "text":
                if item != ref:
                    import difflib

                    errors.append(
                        f"text at {i} "
                        + str(
                            list(
                                difflib.unified_diff(ref["text"].splitlines(), item["text"].splitlines(), n=0)
                            )
                        )[:440]
                    )
            else:
                image = Image.open(BytesIO(base64.b64decode(item["image_url"]["url"].split(",", 1)[1])))
                if not np.array_equal(np.asarray(image), np.asarray(Image.open(sft / ref["image"]))):
                    errors.append(f"image at {i}: {ref['image']}")
        calls.append(planner)
        choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=answer))
        return SimpleNamespace(choices=[choice])

    init = OpenAICompatibleGUIAgent.__init__

    def scripted(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.client.chat.completions.create = respond

    with patch.object(OpenAICompatibleGUIAgent, "__init__", scripted):
        result = _eval_one_episode(
            suite=plan["suite"],
            task_id=plan["task_id"],
            trial=plan["trial_id"],
            base_url="http://127.0.0.1:1/v1",
            model="recorded_actions_only",
            out_dir=out,
            sam2_ckpt="",
            shared_pred=None,
            eval_mode="semantic_click",
            max_turns=24,
            planner_temp=0,
            grounder_temp=0,
            max_tokens=2048,
            max_fail_videos_per_task=0,
            gpu_id=0,
        )
    print(
        "Recorded replay", result["success"], sum(calls), len(calls) - sum(calls), result["error"], errors[:3]
    )
    if (
        errors
        or len(calls) != len(expected)
        or not result["success"]
        or result["parse_errors"]
        or result["epipolar_rejections"]
    ):
        raise ValueError("Harness and training data diverged")


if __name__ == "__main__":
    check_harness(Path(sys.argv[1]), Path(sys.argv[2]))
