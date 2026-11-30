"""Reproduce Theorem 1 (Optimal Micro-Probe Amplitude U-Curve) and save publication-grade plot.

Verifies the exact noise-curvature trade-off:
  - Forward difference: E[||J_hat - J*||_F] <= c1 * sigma_pix / delta + c2 * L * delta   -> delta* ~ (sigma/L)^(1/2)
  - Central difference: E[||J_hat - J*||_F] <= c1 * sigma_pix / delta + c3 * L3 * delta^2 -> delta* ~ (sigma/L3)^(1/3)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wiggle2click.envs.synthetic import SyntheticTabletopEnv, TabletopConfig
from wiggle2click.geometry import ActiveJacobianProber, ProbeConfig
from wiggle2click.tracker import GroundTruthNoisyTracker


def run_theorem1_sweep(
    deltas_m: np.ndarray,
    sigma_pix: float = 0.6,
    n_trials: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep probe step delta and measure relative Frobenius Jacobian error vs true analytical J*."""
    fwd_mean, fwd_std = [], []
    cnt_mean, cnt_std = [], []

    env = SyntheticTabletopEnv(TabletopConfig(seed=0))
    # Place arm moderately close to cam1 so perspective curvature L is clearly visible
    env.reset(ee_pos=np.array([0.16, -0.08, 0.22]))
    J_true = env.true_jacobian_at_current_pose(dof=3, mode="tcp")
    j_norm = float(np.linalg.norm(J_true, ord="fro"))

    for delta in deltas_m:
        e_fwd, e_cnt = [], []
        for trial in range(n_trials):
            for method, bucket in (("forward", e_fwd), ("central", e_cnt)):
                env.reset(ee_pos=np.array([0.16, -0.08, 0.22]))
                tracker = GroundTruthNoisyTracker(env, mode="tcp", sigma_pix=sigma_pix, seed=1000 * trial + int(delta * 1e4))
                prober = ActiveJacobianProber(
                    dof=3, config=ProbeConfig(delta_trans=float(delta), method=method)  # type: ignore[arg-type]
                )
                J_hat, _ = prober.probe(env, tracker)
                rel_err = float(np.linalg.norm(J_hat - J_true, ord="fro") / j_norm)
                bucket.append(rel_err)

        fwd_mean.append(float(np.mean(e_fwd)))
        fwd_std.append(float(np.std(e_fwd)))
        cnt_mean.append(float(np.mean(e_cnt)))
        cnt_std.append(float(np.std(e_cnt)))

    return np.array(fwd_mean), np.array(fwd_std), np.array(cnt_mean), np.array(cnt_std)


def main() -> None:
    deltas_m = np.array([0.002, 0.004, 0.007, 0.012, 0.020, 0.032, 0.050, 0.080, 0.125, 0.180])
    sigma_pix = 0.25
    fwd_m, fwd_s, cnt_m, cnt_s = run_theorem1_sweep(deltas_m, sigma_pix=sigma_pix, n_trials=40)

    best_fwd_cm = deltas_m[int(np.argmin(fwd_m))] * 100.0
    best_cnt_cm = deltas_m[int(np.argmin(cnt_m))] * 100.0
    print("Theorem 1 Probe Step Sweep (sigma_pix = 0.25 px):")
    for d, fm, cm in zip(deltas_m * 100.0, fwd_m, cnt_m):
        print(f"  delta = {d:5.2f} cm | Forward rel err = {fm*100:5.2f}% | Central rel err = {cm*100:5.2f}%")
    print(f"Optimal delta*: Forward = {best_fwd_cm:.2f} cm (err={fwd_m.min()*100:.2f}%), "
          f"Central = {best_cnt_cm:.2f} cm (err={cnt_m.min()*100:.2f}%)")

    # Plot clean ICML-style log-log U-curve showing -1 noise slope vs +1/+2 curvature slope
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
    d_cm = deltas_m * 100.0
    ax.plot(d_cm, fwd_m * 100, "-o", color="#B45309", lw=2.0, ms=5, label=f"Forward Diff (best $\\delta^*={best_fwd_cm:.1f}$ cm, min={fwd_m.min()*100:.1f}%)")
    ax.fill_between(d_cm, np.maximum((fwd_m - fwd_s) * 100, 0.2), (fwd_m + fwd_s) * 100, color="#B45309", alpha=0.14)

    ax.plot(d_cm, cnt_m * 100, "-s", color="#0F766E", lw=2.2, ms=5, label=f"Central Diff — Ours (best $\\delta^*={best_cnt_cm:.1f}$ cm, min={cnt_m.min()*100:.1f}%)")
    ax.fill_between(d_cm, np.maximum((cnt_m - cnt_s) * 100, 0.2), (cnt_m + cnt_s) * 100, color="#0F766E", alpha=0.16)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Micro-Probe Step Amplitude $\\delta$ (cm, log scale)", fontsize=10.5)
    ax.set_ylabel("Relative Jacobian Error $\\|\\hat{J}_0 - J^*\\|_F / \\|J^*\\|_F$ (%, log)", fontsize=10.0)
    ax.set_title("Theorem 1: Noise–Curvature Trade-Off in Active Probing", fontsize=11.0, fontweight="bold", color="#1B365D")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.8, loc="upper right")
    plt.tight_layout()
    out_path = out_dir / "theorem1_ucurve.png"
    fig.savefig(out_path)
    print(f"Saved U-curve plot to {out_path.resolve()}")


if __name__ == "__main__":
    main()
