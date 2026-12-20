"""Adapt a private copy of Fast-RUA to the same Panda, task files and dynamics used by W2C."""

from pathlib import Path
import shutil

p = Path("bridge")
# Never replace an existing deployment or an active collection worker's sources.
shutil.copytree("fast/harness", p)
base = Path("src/rua_harness/benches")


def patch(file, changes):
    file = base / file
    s = (Path("fast/harness") / file).read_text()
    for a, b in changes:
        assert a in s, a
        s = s.replace(a, b)
    (p / file).write_text(s)


patch(
    "arm.py",
    [
        ("gripper0_right_finger", "gripper0_finger"),
        ("gripper0_right_right_gripper", "gripper0_right_gripper"),
    ],
)
patch(
    "armserver.py",
    [
        (
            'egl.pin(os.environ.get("HEXA_EGL_DEVICE"))',
            'if os.getenv("MUJOCO_GL")!="osmesa": egl.pin(os.environ.get("HEXA_EGL_DEVICE"))',
        ),
        (
            "    def handle(self, op: str, args: dict) -> dict:",
            """    def handle(self, op: str, args: dict) -> dict:
        if self.sim is not None:
            self.sim.op = op
            self.sim.serial = getattr(self.sim,'serial',0) + 1""",
        ),
    ],
)
patch(
    "libero/control.py",
    [
        (
            'super().__init__(sim, robot.composite_controller.part_controllers["right"], robot.gripper["right"], log=log)',
            """assert robot.controller.use_delta
        robot.controller.input_type="delta"
        robot.controller.origin_ori=np.eye(3)
        super().__init__(sim, robot.controller, robot.gripper, log=log)""",
        )
    ],
)
patch(
    "libero/sim.py",
    [
        ("from liberopro.liberopro", "from libero.libero"),
        ("gripper0_right_grip_site", "gripper0_grip_site"),
        ("gripper0_right_finger_joint", "gripper0_finger_joint"),
        ("env.seed(seed)", "env.seed(42 + seed)"),
        (
            "        return self.facts",
            """        self.op="reset"
        self.serial=0
        self.record(None)
        return self.facts

    def record(self, action):
        import json, hashlib
        path=os.getenv("TEACHER_TRACE")
        if not path:return
        world=np.linalg.inv(self.to_start) @ self.site_pose()
        tips=np.array([self.data.geom_xpos[self.model.geom(n).id] for n in A.PANDA_PADS])
        row=dict(step=self.steps,op=self.op,seq=self.serial,success=self.success,
                 site=world.tolist(),center=tips.mean(0).tolist(),width=self.finger_width(),
                 action=None if action is None else np.asarray(action).tolist())
        if action is None:
            row.update(task=self.task,facts=self.facts,initial_hash=hashlib.sha256(np.asarray(self.init_states[self.facts['init_state']],dtype='<f8').tobytes()).hexdigest())
        with open(path,'a') as f:f.write(json.dumps(row,default=lambda a:a.tolist())+'\\n')
""",
        ),
        ("        return not self.over", "        self.record(action)\n        return not self.over"),
    ],
)
