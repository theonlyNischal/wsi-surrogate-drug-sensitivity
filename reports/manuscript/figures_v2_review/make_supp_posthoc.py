#!/usr/bin/env python
"""Supplementary section for the POST-HOC partner analysis: methods, results, Table S24, Fig. S1. Reads the saved post-hoc
outputs only (results_A.json, results_B.json); nothing is recomputed. Writes supp_posthoc_FT.tex.
  python3 -I reports/manuscript/figures_v2_review/make_supp_posthoc.py"""
import json
from pathlib import Path

H = Path(__file__).parent
P = H.parents[2] / "outputs/POSTHOC_2026-12-02_shuffled_partner"
A = json.loads((P / "results_A.json").read_text()); B = json.loads((P / "results_B.json").read_text())
neg = lambda s: s.replace("-", "$-$")
pf = lambda r: "$\\le$10$^{-4}$" if r["p_one_sided"] <= 1 / (r["n_perm"] + 1) + 1e-12 else f"{r['p_one_sided']:.3g}"
ENC = ("uni", "uni2h")


def rowA(label, key, fmt="{:.4f}", scale=1.0):
    cells = []
    for e in ENC:
        r = A[e][key]
        cells += [neg(fmt.format(r["stat"] * scale)), neg(f"{r['null_mean'] * scale:.4f}") + " (" + f"{r['null_sd'] * scale:.4f}" + ")",
                  neg(f"{r['z']:.1f}"), pf(r)]
    return f"{label} & " + " & ".join(cells) + " \\\\\n"


tabA = "".join([
    rowA("A1 primary: alignment with the assigned partner", "a"),
    rowA("\\quad part on the top three label factors", "a_gen"),
    rowA("\\quad part beyond the top three factors", "a_rem"),
    rowA("A2 cosine alignment", "cos", "{:.3f}"),
    rowA("A3 closeness share (\\%)", "C", "{:.1f}", 100),
    rowA("A4 null matched on partner ER", "A4_ER_matched"),
    rowA("A4 null matched on partner PAM50", "A4_PAM50_matched"),
    rowA("A5 combined model", "A5_combined_model"),
    rowA("A5 $k$-NN targets", "A5_knn_targets"),
    rowA("A5 mean over slides", "A5_mean_representation"),
    rowA("A6 shuffled vs.\\ disjoint (descriptive)", "A6_disjoint_reference_descriptive"),
    rowA("Negative control: reversed mapping", "reverse_mapping_control")])
tabB = ""
for m, lab in (("B1", "B1 within patient"), ("B2", "B2 between patients (descriptive)"), ("B3", "B3 within patient, shuffled $-$ disjoint (descriptive)")):
    for p_, pl in (("ER", "ER different"), ("PAM50", "PAM50 different"), ("dist", "target distance")):
        cells = []
        for e in ENC:
            r = B[e][f"{m}_{p_}"]
            cells += [neg(f"{r['stat']:+.3f}"), neg(f"{r['z']:.1f}"), pf(r), (f"{r['p_holm']:.3g}" if m == "B1" else "--")]
        tabB += f"{lab if p_ == 'ER' else ''} & {pl} & " + " & ".join(cells) + " \\\\\n"
    tabB += "\\midrule\n"
tabB = tabB[: -len("\\midrule\n")]
inf = B["informative_patients"]
tex = r"""\clearpage
\section*{Supplementary Results: post-hoc analysis of the shuffled-pairing arm (exploratory)}

\paragraph{Status.} This analysis is exploratory and post hoc. It was designed after the disjoint $-$ shuffled deviation had been observed; its protocol (hypotheses, statistics, null distributions, readings and software tests) was fixed and recorded before any partner-level quantity was computed, with three dated amendments before the diagnostics ran (corrections to effect-size reporting and to the description of conditional inference, an implementation note on reproducing the locked computation, and an exact prediction-identity gate). It was not part of the locked analysis plan and was not preregistered. All $p$-values are conditional permutation $p$-values: the fitted predictions (and, for B, the locked losses) are held fixed and only the partner labels are reassigned. They measure conditional, partner-specific association, not the effect that retraining under other partner assignments would have, and they do not test the internal mechanism of contrastive pretraining.

\paragraph{Methods.} Out-of-fold predictions were regenerated on CPU with the unchanged locked analysis code, gated on byte-identical reproduction of the locked per-patient losses and on bitwise identity of every saved prediction with the prediction captured in that run. The partner of a half-A patient in a given pretraining seed is the patient whose RNA its slide received under the recorded derangement; derangements differ between seeds (so each patient has three partners) and are shared by the two tile encoders. For patient $i$ and seed $s$, the primary statistic (A1) is the dot product, averaged over the 178 drugs, of the prediction change (shuffled $-$ exposed) with the partner's standardised target vector minus the mean target vector of the other half-A patients of the fold; shrinkage towards the mean and loss of the patient's own information therefore contribute zero in expectation under random partners. It was averaged over seeds and then over the 525 half-A patients. The null distribution used 10,000 derangements drawn independently for each fold and seed. Secondary analyses (Table~S24) were the split onto the top three training-set label factors and the remainder (A1), cosine alignment (A2), the share of patient--seed cases in which the shuffled prediction was closer to the partner's targets than the exposed prediction (A3), nulls restricted to partners of the same ER or PAM50 class as the assigned partner (A4), other models, targets and representations (A5), the shuffled $-$ disjoint change (A6, descriptive) and a reversed-mapping negative control. Diagnostic B regressed the shuffled $-$ exposed per-patient loss on partner mismatch (ER status, PAM50 subtype, distance between the two target vectors) with patient and fold $\times$ seed fixed effects (B1; identified from the change of partner across a patient's seeds; Holm correction over the three predictors), between patients with fold, own subtype, exposed loss and target magnitude as covariates (B2, descriptive), and for shuffled $-$ disjoint (B3, descriptive). Synthetic tests before the analysis confirmed nominal false-positive rates under noise, shrinkage and loss of own information (500 replicates each) and detection of planted alignment.

\paragraph{Results.} With both tile encoders the prediction change was aligned with the assigned partner's targets far beyond the permutation null (A1; Table~S24, Fig.~S1a), in the part on the three shared label factors (about 87\% of A1) and beyond them (about 13\%); it exceeded nulls restricted to partners of the same ER status or PAM50 subtype, held for the combined model, $k$-NN targets and the mean-over-slides representation, and was absent for the reversed mapping. The shuffled prediction was closer to the assigned partner's targets than the exposed prediction in 93.5\% (UNI) and 94.2\% (UNI2-h) of patient--seed cases, against 59.6\% and 58.5\% under the null (Fig.~S1b). Within patients, the shuffled-arm loss penalty was larger when the partner's targets were more distant and, more weakly, when the partner differed in ER status or PAM50 subtype (B1; Fig.~S1c); """ + f"""{inf['ER']['patients_with_within_patient_variation']} patients contributed within-patient variation in ER mismatch and {inf['PAM50']['patients_with_within_patient_variation']} in PAM50 mismatch. """ + r"""In the secondary between-patient analyses (B2), ER and PAM50 mismatch showed no statistically detectable association with the penalty, whereas target distance was associated; this contradictory class-level evidence is reported as such. The part of the alignment beyond the three shared factors is variation beyond those factors of the surrogate targets; it is not evidence of drug-specific biology.

\begin{table}[!ht]
\centering
\caption{Post-hoc analysis of the shuffled-pairing arm (exploratory): every pre-specified statistic. Image ridge, ridge LN\_IC$_{50}$ targets, selected slide unless stated. Null: 10,000 random derangements per fold and seed (A) or the same derangements recomputing the predictors (B), with predictions and losses held fixed; null mean (SD) shown; one-sided conditional $p$ ($\le$10$^{-4}$ is the smallest attainable). B: $\beta$ is the change in per-patient loss per unit of the predictor (mismatch indicators; distance in RMS target units).}
\label{tab:s24}
\footnotesize
\textbf{(a) Partner alignment (Diagnostic A).}\\[2pt]
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{UNI} & \multicolumn{4}{c}{UNI2-h} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Statistic & Observed & Null mean (SD) & $z$ & $p$ & Observed & Null mean (SD) & $z$ & $p$ \\
\midrule
""" + tabA + r"""\bottomrule
\end{tabular}}

\vspace{8pt}
\textbf{(b) Mismatch severity (Diagnostic B).}\\[2pt]
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrrrr}
\toprule
 & & \multicolumn{4}{c}{UNI} & \multicolumn{4}{c}{UNI2-h} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Analysis & Predictor & $\beta$ & $z$ & $p$ & $p$ (Holm) & $\beta$ & $z$ & $p$ & $p$ (Holm) \\
\midrule
""" + tabB + r"""\bottomrule
\end{tabular}}
\end{table}

\begin{figure}[!ht]
\centering
\includegraphics[width=\textwidth]{figS_posthoc_partner.pdf}
\caption{\textbf{Post-hoc exploratory analysis of the shuffled-pairing arm.} (a) Alignment of the shuffled $-$ exposed prediction change with the assigned RNA partner's surrogate targets, centred on the other half-A patients of the fold; vertical lines: observed values for UNI and UNI2-h tile features; grey: distributions under 10,000 random derangements per fold and seed with predictions held fixed; triangles: reversed partner mapping (negative control). (b) Share of patient--seed cases in which the shuffled prediction was closer to the partner's targets than the exposed prediction; grey band: central 95\% of the permutation null, with its mean. (c) Within-patient association of the shuffled $-$ exposed loss penalty with partner mismatch (ER status, PAM50 subtype, target distance), as $z$-scores against the permutation null (patient and fold $\times$ seed fixed effects); grey band: $|z|<1.96$. Designed after the deviation was observed; $p$-values are conditional on the fitted encoders and measure association, not the effect of retraining or the internal mechanism.}
\label{fig:s1}
\end{figure}
"""
(H / "supp_posthoc_FT.tex").write_text(tex)
print("wrote supp_posthoc_FT.tex")
