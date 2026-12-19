"""CPU microbenchmark: immutable synthetic stereo observations, no policy calls."""
import argparse
import json
import os
import platform
from time import perf_counter_ns
from types import SimpleNamespace

import cv2
import numpy as np
from wiggle2click import execution as ex
from wiggle2click.servo import WeightedBroydenServo
from wiggle2click.types import TrackingState
from wiggle2click.discovery import _finger_labels


J = np.array([[500., 0., 0.], [0., -500., 100.], [0., 0., -500.], [50., 500., 0.]])
feedback = SimpleNamespace(contact_triggered=False, applied_delta=None)


class Scene:
    def __init__(self):
        self.position = np.array([.18, .07, -.06])

    def read_cameras(self):
        return TrackingState(J @ self.position, np.ones(4))

    def update(self, frame):
        return frame

    def move_delta(self, dx):
        self.position += dx
        return feedback


def measure(mode):
    scene = Scene()
    ctrl = WeightedBroydenServo(dof=3)
    trace = ex.new_trace(scene.read_cameras()) if mode != "off" else None
    token = ex.current.set(trace)
    try:
        _, _, outcome = ctrl.servo_to_target(scene, scene, J, np.zeros(4), tcp_only=True)
        data = json.dumps(trace, allow_nan=False) if trace else ""
        return outcome.steps_taken, len(data), scene.position.tolist()
    finally:
        ex.current.reset(token)


def benchmark():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, default=100)
    n = p.parse_args().loops
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__, loops=n)))
    cv2.setNumThreads(1)
    modes = ["off", "light", "detail", "verify"]
    reference = None
    for i in range(8):
        for mode in modes[::1 if i % 2 else -1]:
            os.environ["WIGGLE_EXECUTOR_LOG"] = mode if mode != "verify" else "light"
            os.environ["WIGGLE_VERIFY_CONVERGENCE"] = str(int(mode == "verify"))
            steps, size, pose = measure(mode)
            reference = pose if reference is None else reference
            assert pose == reference
            start = perf_counter_ns()
            for _ in range(n):
                measure(mode)
            print(json.dumps(dict(test="servo", mode=mode, cycle=i, steps=steps, bytes=size,
                                  mean_us=(perf_counter_ns()-start)/(1000*n))))
    features = np.random.default_rng(0).normal(size=(500, 4)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    for i in range(8):
        for setting in ["0", "1"][::1 if i % 2 else -1]:
            os.environ["WIGGLE_DETERMINISTIC_REANCHOR"] = setting
            start = perf_counter_ns()
            for _ in range(n):
                _finger_labels(features, criteria, 8)
            print(json.dumps(dict(test="cluster", mode=setting, cycle=i,
                                  mean_us=(perf_counter_ns()-start)/(1000*n))))


if __name__ == "__main__":
    benchmark()
