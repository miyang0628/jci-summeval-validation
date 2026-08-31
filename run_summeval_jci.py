"""
run_summeval_jci_v2.py
----------------------
Validation of the paper's reproducibility metrics on the public SummEval
human annotations, with a principled choice of the two components.

Because SummEval has no repeated-run LLM ratings, we validate the *metric
machinery* on the ordinal human judgments it does contain:

  alpha_intra : ordinal Krippendorff alpha across the 3 EXPERT raters
                (self-consistency of a rater pool on a fixed ordinal scale).

  kappa_w     : quadratically weighted Cohen's kappa under a LEAVE-ONE-EXPERT-OUT
                protocol -- each expert's grade against the rounded-mean grade of
                the other two experts, averaged over the three held-out experts.
                This is the SummEval analogue of "one rater vs a reference built
                from the same rubric", matching the human-AI agreement role of
                kappa_w far better than an expert-vs-crowd contrast (the crowd
                pool is documented to be noisier and to grade on a different
                distribution, which would conflate rater-pool bias with the
                quantity we want).

We also REPORT expert-vs-crowd kappa for transparency, to show explicitly why
it is the wrong reference and how the gate reacts to it.

Reported numbers are a methodological demonstration only; SummEval dimensions
are not safety-health grades.
"""

import json
import numpy as np
import pandas as pd
from jci_metrics import (
    krippendorff_alpha_ordinal,
    weighted_cohen_kappa,
    jci, phi, qtv, decision_band,
)

DIMS = ["coherence", "consistency", "fluency", "relevance"]
DATA = "model_annotations.aligned.jsonl"


def load():
    return [json.loads(l) for l in open(DATA)]


def rmean(vals):
    return int(np.rint(np.mean(vals)))


def loo_expert_kappa(recs, dim):
    """Leave-one-expert-out weighted kappa, averaged over the 3 held-out experts."""
    kappas = []
    for held in range(3):
        y_held, y_ref = [], []
        for r in recs:
            ea = r["expert_annotations"]
            if len(ea) != 3:
                continue
            others = [ea[k][dim] for k in range(3) if k != held]
            y_held.append(ea[held][dim])
            y_ref.append(rmean(others))
        kappas.append(weighted_cohen_kappa(y_held, y_ref, n_categories=5))
    return float(np.mean(kappas))


def expert_vs_crowd_kappa(recs, dim):
    ex, cr = [], []
    for r in recs:
        ex.append(rmean([a[dim] for a in r["expert_annotations"]]))
        cr.append(rmean([a[dim] for a in r["turker_annotations"]]))
    return weighted_cohen_kappa(ex, cr, n_categories=5)


def main():
    recs = load()
    rows = []
    for dim in DIMS:
        expert_matrix = np.array(
            [[a[dim] for a in r["expert_annotations"]] for r in recs],
            dtype=float,
        )
        a_intra = krippendorff_alpha_ordinal(expert_matrix)
        k_loo = loo_expert_kappa(recs, dim)
        k_crowd = expert_vs_crowd_kappa(recs, dim)
        J = jci(a_intra, k_loo)
        rows.append(dict(
            dimension=dim,
            alpha_intra=a_intra,
            kappa_w_LOO=k_loo,
            JCI=J,
            phi=phi(J),
            band=decision_band(J),
            kappa_w_crowd_ref=k_crowd,
        ))

    # pooled
    big_expert, y_held_all, y_ref_all = [], [], []
    ex_all, cr_all = [], []
    for dim in DIMS:
        for r in recs:
            ea = r["expert_annotations"]
            big_expert.append([a[dim] for a in ea])
            for held in range(3):
                others = [ea[k][dim] for k in range(3) if k != held]
                y_held_all.append(ea[held][dim])
                y_ref_all.append(rmean(others))
            ex_all.append(rmean([a[dim] for a in ea]))
            cr_all.append(rmean([a[dim] for a in r["turker_annotations"]]))
    a_pool = krippendorff_alpha_ordinal(np.array(big_expert, dtype=float))
    k_pool = weighted_cohen_kappa(y_held_all, y_ref_all, n_categories=5)
    k_pool_crowd = weighted_cohen_kappa(ex_all, cr_all, n_categories=5)
    J_pool = jci(a_pool, k_pool)
    rows.append(dict(
        dimension="POOLED",
        alpha_intra=a_pool, kappa_w_LOO=k_pool, JCI=J_pool,
        phi=phi(J_pool), band=decision_band(J_pool),
        kappa_w_crowd_ref=k_pool_crowd,
    ))

    df = pd.DataFrame(rows)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print("\n=== JCI on public SummEval data (n=1600 units per dimension) ===")
    print("alpha_intra: ordinal Krippendorff alpha across 3 experts")
    print("kappa_w_LOO: leave-one-expert-out quadratically weighted Cohen kappa")
    print("kappa_w_crowd_ref: expert-vs-crowd (reported for contrast only)\n")
    print(df.to_string(index=False))

    # Gate the illustrative workload with the real pooled JCI (LOO reference)
    dT, c = 127.5, 40.0
    naive = dT * c
    gated = qtv(dT, c, J_pool)
    print(f"\n=== Gate applied to illustrative workload (dT={dT} h, c=${c}/h) ===")
    print(f"pooled JCI (LOO)     = {J_pool:.3f} ({decision_band(J_pool)})")
    print(f"phi(JCI)             = {phi(J_pool):.3f}")
    print(f"un-gated naive QTV   = ${naive:,.0f}")
    print(f"gated QTV            = ${gated:,.0f}")
    print(f"discount             = ${naive-gated:,.0f} "
          f"({100*(naive-gated)/naive:.1f}%)")

    df.to_csv("results_jci_summeval.csv", index=False)
    with open("results_summary.json", "w") as f:
        json.dump(dict(rows=rows,
                       qtv=dict(dT=dT, c=c, naive=naive, gated=gated,
                                JCI=J_pool, phi=phi(J_pool))),
                  f, indent=2)
    print("\nWrote results_jci_summeval.csv and results_summary.json")


if __name__ == "__main__":
    main()
