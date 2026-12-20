"""Reproduce calibrated CUA motion, or verify a semantic episode with fixed demonstrations."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base / "calibrated"), str(base)]
from dual import png
from inspect_replay import reset
from physical import check, lines, run_step, stable
from primitive_actions import adapter
from replay import Pool


def read(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Movie:
    def __init__(self, f):
        self.stream = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1280x624",
                "-framerate",
                "20",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "3",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(f),
            ],
            stdin=subprocess.PIPE,
        )
        self.n = 0
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        self.title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)

    def add(self, cam, tag, caption, rep=1):
        im = Image.new("RGB", (1280, 624), "#102638")
        im.paste(Image.fromarray(cam.view1), (0, 56))
        im.paste(Image.fromarray(cam.view2), (512, 56))
        if cam.wrist is not None:
            im.paste(Image.fromarray(cam.wrist).resize((256, 256)), (1024, 56))
        draw = ImageDraw.Draw(im)
        draw.text((20, 14), "Wiggle2Click    /    CUA replay", font=self.title, fill="white")
        draw.text((1044, 334), "WRIST VIEW", font=self.font, fill="#86dcce")
        draw.text((1044, 411), tag, font=self.title, fill="#fbd28a")
        draw.text((1044, 475), "Fixed demo points", font=self.font, fill="#bcdae4")
        draw.text((1044, 505), "Playback   2x", font=self.font, fill="#bcdae4")
        draw.text(
            (480, 15),
            "VIEW 1                       VIEW 2                              WRIST",
            font=self.font,
            fill="#98c5ce",
        )
        draw.text((22, 583), caption[:118], font=self.font, fill="white")
        buf = im.tobytes()
        for _ in range(rep):
            self.stream.stdin.write(buf)
        self.n += rep

    def close(self):
        self.stream.stdin.close()
        if self.stream.wait():
            raise RuntimeError("ffmpeg failed")


def replay(d, verify=False):
    src = d / "data"
    meta = read(src / "summary.json")
    evs = lines(src / "replay.jsonl")
    name = meta["episode_id"]
    check(meta["replay_success"] and not meta["in_val400"], "bad episode")
    path = d / ("verified" if verify else "boundaries")
    path.mkdir(exist_ok=True)
    agent = Pool("http://127.0.0.1:1/v1", path)
    movie = None
    if verify:
        (p,) = lines(d / "sft/planner_sft.jsonl")
        g = {r["decision_turn"]: r for r in lines(d / "sft/grounder_sft.jsonl")}
    try:
        reset(agent, meta)
        a = agent._adapter
        report = []
        recs = []
        n = len(evs)
        check(type(agent._tracker).__name__ == "CalibratedHand", "wrong tracker")

        def save_obs(i):
            obs = agent.sessions["new"]["last_obs"]
            for view in ("v1_ov", "v2_ov", "wrist"):
                arr = obs[view]
                if i < n:
                    orig = src / "images" / name / ("t%02d_%s.png" % (i, view))
                    check(np.array_equal(np.asarray(Image.open(orig)), arr), f"changed frame {i} {view}")
                else:
                    (path / (view + ".png")).write_bytes(png(arr))
            return [
                x
                for x in obs["user_text"].splitlines()
                if x.startswith(("Current gripper TCP cursor:", "Current gripper state:"))
            ]

        if verify:
            movie = Movie(path / "replay.mp4")
            original = a._inner_step

            def frame(repeat=1):
                before = a._defer_wrist
                try:
                    a._defer_wrist = False
                    movie.add(a.read_cameras(), tag, caption, repeat)
                finally:
                    a._defer_wrist = before

            def step(*args, **kwargs):
                result = original(*args, **kwargs)
                if a.sim_steps % 2 == 0:
                    frame()
                return result

            a._inner_step = step
        for i, ev in enumerate(evs):
            obs = save_obs(i)
            action = ev["action"]
            pair = ev["targets"]
            old = action
            raw_cmd = old
            if verify:
                raw_cmd = json.loads(p["messages"][2 * i + 2]["content"].split("```json")[-1].split("```")[0])
                action = adapter(raw_cmd)
                if action["action"] == "click":
                    gr = g[i]
                    answer = json.loads(gr["messages"][-1]["content"])
                    check(
                        gr["query"] == raw_cmd["target"] and gr["grounder_mode"] == raw_cmd["grounder_mode"],
                        "semantic mismatch",
                    )
                    pair = [answer[v]["point_2d"] for v in ["v1", "v2"]]
                    ref = ev["targets"] if ev["targets"][0] is not None else [old["view1"], old["view2"]]
                    check(pair == ref, "altered point")
                else:
                    check(action == old, "altered non-click")
                tag = f"TURN {i + 1:02d} / {n:02d}"
                caption = (
                    raw_cmd["action"].upper()
                    + "   "
                    + raw_cmd.get("grounder_mode", "").upper()
                    + "     "
                    + str(raw_cmd.get("target", raw_cmd.get("state", raw_cmd.get("angle_deg", ""))))
                )
                if raw_cmd["action"] in ("drag", "rotate", "done"):
                    caption = json.dumps(raw_cmd, ensure_ascii=False)
                start = movie.n
                frame(9)
            row = run_step(agent, "new", dict(ev, action=action, targets=pair), "")
            diff = float(np.linalg.norm(np.subtract(row["after"]["xyz_m"], ev["after"]["xyz_m"])))
            check(
                diff < 1e-6 and all(row[k] == ev[k] for k in ["before", "after", "done", "success"]),
                f"changed state {i + 1} {diff}",
            )
            record = dict(
                turn=i + 1,
                pre=obs,
                success=row["success"],
                error_m=diff,
                done=row["done"],
                action=raw_cmd,
                source_step=ev["teacher_step"],
                epipolar=row["epipolar_residual"],
                rejected=row["epipolar_rejected"],
            )
            if verify:
                frame(10)
                record.update(start_frame=start, end_frame=movie.n)
            report.append(record)
            print(i + 1, row["success"], diff, flush=True)
        last = save_obs(n)
        check(evs[-1]["success"] and report[-1]["done"], "did not finish")
        if verify:
            frame(18)
            tag = "CHECK ONLY"
            caption = "After task success, hold position for 40 simulation ticks. Excluded from SFT."
        hold = stable(agent, path, meta["stability"]["release"])
        if verify:
            a._inner_step = original
            frame(24)
            movie.close()
            movie = None
        check(hold["stable"] and hold["success_ticks_40"] == 40, "not stable after release")
        write(
            path / "validation.json",
            dict(
                episode=name, mode="semantic" if verify else "source", steps=report, post=last, stability=hold
            ),
        )
    finally:
        if movie:
            movie.close()
        if agent._raw_env is not None:
            agent._raw_env.close()


if __name__ == "__main__":
    replay(Path(sys.argv[1]), "--verify" in sys.argv)
