"""Replay the teacher's original low-level actions, independent of the CUA conversion."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from physical import check, digest, dump, lines, write_rows
from PIL import Image
from rua_harness.benches.libero.server import Server


def audit(src, dest):
    check(not os.getenv("TEACHER_TRACE"), "refusing to write into an existing trace")
    src = Path(src)
    dest = Path(dest)
    dest.mkdir(exist_ok=False, parents=True)
    rows = lines(src / "motion.jsonl")
    facts = rows[0]["facts"]
    result = json.loads(next(src.glob("libero*/result.json")).read_text())
    check(len(rows) == result["step"] + 1, "incomplete trace")
    server = Server()
    server.open(facts["task"], facts["seed"], profile="libero")
    sim = server.sim
    env = sim.rs
    m, d = sim.model, sim.data
    goals = env.parsed_problem["goal_state"]
    names = env.obj_body_id

    def snapshot():
        return dict(
            predicates={" ".join(g): bool(env._eval_predicate(g)) for g in goals},
            xyz={o: d.xpos[b].round(5).tolist() for o, b in names.items()},
        )

    try:
        out = []
        for j, r in enumerate(rows):
            if j:
                sim.step(r["action"])
            err = float(np.max(np.abs(np.linalg.inv(sim.to_start) @ sim.site_pose() - r["site"])))
            check(err < 1.0e-4, f"pose drift at {j}: {err}")
            out.append(dict(step=j, seq=r["seq"], op=r["op"], error=err, **snapshot()))
        write_rows(dest / "teacher_steps.jsonl", out)
        site = [i for i in names if any(i in x for x in env.parsed_problem["obj_of_interest"])]
        print("max error", max(r["error"] for r in out))
        for j, r in enumerate(out):
            if (
                j == 0
                or j == len(out) - 1
                or r["seq"] != out[j + 1]["seq"]
                or r["predicates"] != out[j - 1]["predicates"]
            ):
                print(j, r["op"], list(r["predicates"].values()), *[np.round(r["xyz"][o], 3) for o in site])
        ticks = []
        # Do not run controls past the benchmark horizon on a timeout.
        # A timed-out episode is never eligible even if it settles later.
        sim.rs.ignore_done = True
        for _ in range(40 if result["success"] and not sim.rs.done else 0):
            sim.env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
            ticks.append(bool(sim.env.check_success()))
        im = env.sim.render(width=512, height=512, camera_name="agentview")[::-1].copy()
        Image.fromarray(im).save(dest / "released.png")
        movement = {}
        for g in goals:
            if len(g) != 3 or g[1] not in names:
                continue
            obj = g[1]
            coords = np.asarray([r["xyz"][obj] for r in out])
            movement[obj] = dict(
                lift_m=float(coords[:, 2].max() - coords[0, 2]),
                travel_m=float(np.linalg.norm(coords[-1] - coords[0])),
            )
        container_drift = {
            o: max(float(np.linalg.norm(np.subtract(r["xyz"][o], out[0]["xyz"][o]))) for r in out)
            for o in names
            if o.startswith(("basket_", "wine_rack_", "plate_"))
            and any(len(g) == 3 and g[2].startswith(o) for g in goals)
        }
        sliding_plate = any(list(g)[1:] == ["plate_1", "main_table_stove_front_region"] for g in goals)
        eligible = bool(
            result["success"]
            and all(out[-1]["predicates"].values())
            and all(
                (v["travel_m"] if sliding_plate and k == "plate_1" else v["lift_m"]) > 0.035
                for k, v in movement.items()
            )
            and max(container_drift.values(), default=0) < 0.05
        )
        report = dict(
            eligible_pick_place=eligible,
            object_motion=movement,
            container_drift_m=container_drift,
            source_hash=digest(src / "motion.jsonl"),
            reported=result["success"],
            repeated=all(out[-1]["predicates"].values()),
            max_error=max(r["error"] for r in out),
            final=out[-1],
            release_steps=len(ticks),
            release_ticks=sum(ticks),
            after_release=snapshot(),
        )
        dump(dest / "teacher_physics.json", report)
        print("release", sum(ticks), report["after_release"]["predicates"])
    finally:
        sim.close()


if __name__ == "__main__":
    audit(*sys.argv[1:])
