#!/usr/bin/env python
"""Candidate supplementary figure for the POST-HOC partner analysis. Reads the saved post-hoc outputs only
(outputs/POSTHOC_2026-12-02_shuffled_partner/: results_A.json, results_B.json, null_A_<enc>.npz, null_B_<enc>.npz);
nothing is recomputed.  .venv/bin/python -I reports/manuscript/figures_v2_review/make_figS_posthoc.py
Encoders are neutrals (arm hues are reserved for arms)."""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

H = Path(__file__).parent
P = H.parents[2] / "outputs/POSTHOC_2026-12-02_shuffled_partner"
A = json.loads((P / "results_A.json").read_text()); B = json.loads((P / "results_B.json").read_text())
S.setup()
ENC = [("uni", "UNI", "#3b3a37"), ("uni2h", "UNI2-h", "#8f8e8a")]
V = {"sources_sha256": {f: hashlib.sha256((P / f).read_bytes()).hexdigest() for f in
                        ("results_A.json", "results_B.json", "null_A_uni.npz", "null_A_uni2h.npz", "null_B_uni.npz", "null_B_uni2h.npz")}}
fig = plt.figure(figsize=(S.FULL_W, 70 * S.MM))
# (a) A1 statistic: permutation null (grey) and observed; reverse mapping (negative control)
ax = fig.add_axes([0.06, 0.27, 0.27, 0.6])
for k, (e, el, col) in enumerate(ENC):
    nl = np.load(P / f"null_A_{e}.npz")["a"]
    yb = 1.0 - k * 0.5
    hist, edges = np.histogram(nl, bins=40)
    ax.fill_between(edges[:-1], yb, yb + 0.35 * hist / hist.max(), step="post", color=S.GREY_L, lw=0)
    obs, rev = A[e]["a"]["stat"], A[e]["reverse_mapping_control"]["stat"]
    ax.plot([obs, obs], [yb, yb + 0.38], color=col, lw=1.8)
    ax.scatter([rev], [yb + 0.02], marker="v", s=22, color="white", edgecolor=col, zorder=3)
    ax.text(obs, yb + 0.41, f"{el}: z = {A[e]['a']['z']:.0f}", ha="right", fontsize=S.FS_SMALL, color=S.INK)
    V[f"A1_{e}"] = {"stat": round(obs, 4), "z": round(A[e]["a"]["z"], 1), "reverse_stat": round(rev, 4), "reverse_p": round(A[e]["reverse_mapping_control"]["p_one_sided"], 3)}
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-0.03, 0.26)
ax.set_xlabel("A1: alignment with the assigned partner\n(grey: permutation null; ▽ reverse mapping)")
S.panel(ax, "a", x=0.02, y=1.0)
# (b) A3 closeness: observed share vs null mean and 95% null range
ax = fig.add_axes([0.42, 0.27, 0.22, 0.6])
for k, (e, el, col) in enumerate(ENC):
    nl = np.load(P / f"null_A_{e}.npz")["C"]
    lo, hi = np.quantile(nl, [0.025, 0.975]); obs = A[e]["C"]["stat"]
    ax.plot([lo * 100, hi * 100], [1 - k, 1 - k], color=S.GREY_L, lw=6, solid_capstyle="butt")
    ax.scatter([100 * nl.mean()], [1 - k], marker="|", s=60, color=S.GREY_D)
    ax.scatter([100 * obs], [1 - k], s=34, color=col, zorder=3)
    ax.text(100 * obs, 1 - k + 0.22, f"{100 * obs:.1f}%", ha="center", fontsize=S.FS_SMALL)
    V[f"A3_{e}"] = {"observed_pct": round(100 * obs, 1), "null_mean_pct": round(100 * nl.mean(), 1), "null_95": [round(100 * lo, 1), round(100 * hi, 1)]}
ax.set_yticks([1, 0]); ax.set_yticklabels([el for _, el, _ in ENC]); ax.set_ylim(-0.6, 1.6); ax.set_xlim(50, 100)
ax.set_xlabel("A3: shuffled prediction closer to the\npartner's targets (% of patient-seeds)")
S.panel(ax, "b", x=-0.25, y=1.0)
# (c) B1 within-patient association: z-scores against the permutation null
ax = fig.add_axes([0.76, 0.27, 0.22, 0.6])
preds = [("ER", "ER different"), ("PAM50", "PAM50 different"), ("dist", "target distance")]
for k, (e, el, col) in enumerate(ENC):
    for j, (p_, pl) in enumerate(preds):
        r = B[e][f"B1_{p_}"]; yy = 2 - j + (0.15 if k == 0 else -0.15)
        ax.scatter([r["z"]], [yy], s=26, color=col, zorder=3, label=el if j == 0 else None)
        V[f"B1_{e}_{p_}"] = {"beta": round(r["stat"], 3), "z": round(r["z"], 1), "p_holm": round(r["p_holm"], 4)}
ax.axvspan(-1.96, 1.96, color=S.GRID, lw=0)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels([pl for _, pl in preds]); ax.set_xlim(-3, 18)
ax.set_xlabel("B1: within-patient association\n(z vs. permutation null)")
ax.legend(loc="center right", handletextpad=0.1)
S.panel(ax, "c", x=-0.5, y=1.0)
fig.savefig(H / "figS_posthoc_partner.pdf"); fig.savefig(H / "figS_posthoc_partner.png", dpi=220); plt.close(fig)
(H / "figS_posthoc_values.json").write_text(json.dumps(V, indent=1) + "\n")
print(json.dumps({k: v for k, v in V.items() if k != "sources_sha256"}))
