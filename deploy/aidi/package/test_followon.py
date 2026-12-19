from copy import deepcopy
from pathlib import Path

from check_rft_summary import validate
from merge_robot import planner_row
from rft_gate import GOALS, quotas


def rejects(fn, marker):
    try:
        fn()
    except ValueError as exc:
        assert marker in str(exc)
    else:
        raise AssertionError(f"expected rejection: {marker}")


if __name__ == "__main__":
    expected = quotas(Path(__file__).with_name("targets.csv"), GOALS)
    summary = dict(accepted=3100, soft_target=3100, tasks=[
        dict(suite=suite, task=t, kept=n, target=n, pending=0)
        for (suite, t), n in expected.items()
    ])
    validate(summary, expected)
    partial = deepcopy(summary)
    partial["tasks"][0]["pending"] = 1
    rejects(lambda: validate(partial, expected), "RFT_NOT_READY")

    action = dict(action="gripper", state="close")
    response = dict(choices=[dict(message=dict(content='{"action":"gripper","state":"close"}',
                                              reasoning="The box is between the fingers."))])
    turn = dict(turn=1, system_prompt="test", pre=dict(images=["1.png", "2.png", "3.png"]),
                user_text="Grasp the box.", planner_response=response,
                planner_action=action, feedback=dict(instruction="Grasp the box."))
    episode = dict(suite="libero_object", task=1, trial=27)
    planner_row(Path("example"), episode, "images", [turn])
    response["choices"][0]["message"]["reasoning"] += '\n```json\n{}\n```'
    rejects(lambda: planner_row(Path("example"), episode, "images", [turn]), "code fence")
    print("PASS: quota handoff and normalized Planner labels")
