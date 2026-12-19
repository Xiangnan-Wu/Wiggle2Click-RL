"""Run through the simulator's Python wrapper, before starting Ray."""
import os

from eval_pure_air_1000ep_pool import DEFAULT_SUITES, _make_env
from OpenGL import GL

gpu = int(os.environ["MUJOCO_EGL_DEVICE_ID"])
suite = DEFAULT_SUITES[gpu % len(DEFAULT_SUITES)]
env, _, _ = _make_env(suite, 0, 0, gpu_id=gpu)
try:
    if os.getenv("WIGGLE_V2_STAGE") == "1":
        from wiggle2click.credit_v2 import goal_snapshot
        values = goal_snapshot(env, False)
        status = "unavailable" if values is None else ("single" if not values else "multi")
        print(f"V2_PREDICATE_PROBE suite={suite} task=0 status={status}", flush=True)
        # Report the actual cluster task definitions even if its LIBERO fork differs.
        try:
            from libero.libero.benchmark import get_benchmark_dict
            from libero.libero.envs.bddl_utils import robosuite_parse_problem
            bench = get_benchmark_dict()[suite]()
            counts = [len(robosuite_parse_problem(bench.get_task_bddl_file_path(i))["goal_state"])
                      for i in range(10)]
            print(f"V2_GOAL_COUNTS suite={suite} task_0_to_9={counts}", flush=True)
        except Exception as exc:
            print(f"V2_GOAL_COUNTS suite={suite} unavailable={exc!r}", flush=True)
    for camera, size in (("agentview", 512), ("sideview", 512), ("robot0_eye_in_hand", 256)):
        frame = env.sim.render(camera_name=camera, width=size, height=size)
        if frame.shape != (size, size, 3) or frame.min() == frame.max():
            raise RuntimeError(f"Invalid LIBERO frame: {gpu=} {camera=} {frame.shape=}")
    vendor = GL.glGetString(GL.GL_VENDOR)
    if not vendor or b"NVIDIA" not in vendor:
        raise RuntimeError(f"Unexpected LIBERO renderer: {vendor!r}")
    print(f"LIBERO_RENDER_OK gpu={gpu} suite={suite} cameras=3 vendor={vendor!r}", flush=True)
finally:
    env.close()
