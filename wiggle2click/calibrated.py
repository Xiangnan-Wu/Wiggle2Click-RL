"""Calibrated adapter for the fixed LIBERO camera pair. No image tracker or physical probes."""

import numpy as np
from scipy.spatial.transform import Rotation

from wiggle2click.types import TrackingState

# LIBERO Panda tool-frame offsets in meters at the reference opening.
G = {
    "local_offsets_m": [
        [0.000017839106005754962, 0.04848338384785395, 0.011399679379050544],
        [-0.000017876535826013465, -0.04846474761316534, 0.011400579202329874],
        [1.582029926076546e-8, 0.000013439532020378225, -0.09699987075222655],
    ],
    "axis": [0.000368399461323912, 0.9999999320978431, -0.000009281491088792862],
    "gap0_m": 0.07994813804400751,
}


class CalibratedHand:
    def __init__(self, adapter, render_size=512):
        self.adapter = adapter
        self.n = render_size
        self.cameras = {}
        self.calls = 0

    def initialize(self, batch, *args, **kw):
        self.cameras.clear()
        return self.update(batch)

    def set_action_hint(self, **kwargs):
        pass

    def wrist_axis_3d(self):
        return -self.adapter._ee_rotmat()[:, 2]

    def _proj(self, cam, point):
        if cam not in self.cameras:
            s = self.adapter.sim
            k = s.model.camera_name2id(cam)
            self.cameras[cam] = (
                s.data.cam_xpos[k].copy(),
                s.data.cam_xmat[k].reshape(3, 3).copy(),
                self.n * 0.5 / np.tan(np.deg2rad(s.model.cam_fovy[k]) / 2),
            )
        pos, R, f = self.cameras[cam]
        x, y, z = R.T @ (point - pos)
        if z >= -1e-4:
            raise ValueError("point behind camera")
        return self.n * 0.5 + np.array([x, -y]) * f / (-z)

    def offsets(self, yaw=0.0):
        g = self.adapter
        gap = float(g.gripper_opening_m())
        if not np.isfinite(gap) or not 0 <= gap < 0.13:
            raise ValueError("invalid gripper width")
        local = np.array(G["local_offsets_m"]) + np.outer([0.5, -0.5, 0.0], G["axis"]) * (gap - G["gap0_m"])
        rot = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix() @ g._ee_rotmat()
        return local @ rot.T

    def pixels(self, d):
        coords = self.adapter._ee_pos() + d[:3] + self.offsets(d[3])
        return np.concatenate([self._proj(c, p) for c in ("agentview", "sideview") for p in coords])

    def update(self, batch):
        self.calls += 1
        return TrackingState(pixels=self.pixels(np.zeros(4)), visibility=np.ones(12))

    def probe(self, env, tracker, *args, **kwargs):
        # Evaluate virtual displacements on the projection model. No simulator steps.
        if tracker is not self:
            raise ValueError("wrong tracker")
        h = 1e-5
        J = np.column_stack([(self.pixels(x) - self.pixels(-x)) / (2 * h) for x in np.eye(4) * h])
        if not np.isfinite(J).all() or np.linalg.matrix_rank(J) != 4:
            raise ValueError("singular calibrated jacobian")
        return J, self.update(None)

    probe_translation = probe

    def sync_for_action(self):
        """Refresh MuJoCo's derived transforms and robot observables without a physics step.

        The demonstration recorder takes a state snapshot between actions. Refresh
        in exactly the same order at inference, before reading control feedback.
        """
        sim = self.adapter.sim
        sim.set_state(sim.get_state())
        sim.forward()
        self.adapter._last_obs = self.adapter.env.env._get_observations(force_update=True)
        return self.update(None)
