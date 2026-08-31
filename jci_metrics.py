"""
jci_metrics.py
--------------
Reference implementation of the reproducibility metrics used in the paper
"Measuring the Value of Generative-AI Automation in Regulatory Qualitative
Assessment: A Reproducibility-Centered Framework".

Implements, in self-contained NumPy:
  * ordinal Krippendorff's alpha  (Eq. A.1-A.2)   -> alpha_intra
  * quadratically weighted Cohen's kappa (Eq. A.3) -> kappa_w
  * composite JCI = alpha_intra * kappa_w          (Eq. A.4 / Eq. 1)
  * quality-adjustment factor phi(JCI)             (Eq. A.7)
  * QTV = dT * c * phi(JCI)                         (Eq. A.6 / Eq. 2)

No external statistics packages are used, so every reported number can be
regenerated exactly from raw integer ratings.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Ordinal Krippendorff's alpha
# ---------------------------------------------------------------------------
def krippendorff_alpha_ordinal(reliability_matrix):
    """
    Ordinal Krippendorff's alpha.

    Parameters
    ----------
    reliability_matrix : 2-D array-like, shape (n_units, n_raters)
        Integer grades. Use np.nan for missing values. Grades are assumed to
        be consecutive integers starting at the minimum observed value.

    Returns
    -------
    float
        Ordinal alpha in (-inf, 1].
    """
    M = np.asarray(reliability_matrix, dtype=float)
    n_units = M.shape[0]

    # Observed values and their integer coding
    vals = np.unique(M[~np.isnan(M)])
    vals = np.sort(vals)
    v_index = {v: i for i, v in enumerate(vals)}
    V = len(vals)

    # Per-unit value counts (only units with >= 2 ratings contribute)
    unit_counts = np.zeros((n_units, V))
    for u in range(n_units):
        row = M[u][~np.isnan(M[u])]
        for x in row:
            unit_counts[u, v_index[x]] += 1

    m_u = unit_counts.sum(axis=1)                # ratings per unit
    valid = m_u >= 2
    unit_counts = unit_counts[valid]
    m_u = m_u[valid]
    n_total = m_u.sum()                          # total pairable ratings

    # Marginal counts n_c across all units
    n_c = unit_counts.sum(axis=0)

    # Ordinal distance metric:
    #   delta(c,k)^2 = ( sum_{g=c..k} n_g  -  (n_c + n_k)/2 )^2
    cum = np.cumsum(n_c)

    def ord_delta2(c, k):
        if c > k:
            c, k = k, c
        s = cum[k] - (cum[c - 1] if c > 0 else 0.0)   # sum_{g=c..k} n_g
        return (s - (n_c[c] + n_c[k]) / 2.0) ** 2

    D = np.zeros((V, V))
    for c in range(V):
        for k in range(V):
            D[c, k] = ord_delta2(c, k)

    # Observed disagreement
    Do_num = 0.0
    for u in range(unit_counts.shape[0]):
        cnt = unit_counts[u]
        for c in range(V):
            for k in range(V):
                if c != k:
                    Do_num += cnt[c] * cnt[k] * D[c, k]
        Do_num /= 1.0  # placeholder to keep structure explicit
    # Divide each unit contribution by (m_u - 1); do it cleanly below instead
    Do_num = 0.0
    for u in range(unit_counts.shape[0]):
        cnt = unit_counts[u]
        pair = 0.0
        for c in range(V):
            if cnt[c] == 0:
                continue
            for k in range(V):
                if c != k and cnt[k] != 0:
                    pair += cnt[c] * cnt[k] * D[c, k]
        Do_num += pair / (m_u[u] - 1)
    Do = Do_num / n_total

    # Expected disagreement
    De_num = 0.0
    for c in range(V):
        for k in range(V):
            if c != k:
                De_num += n_c[c] * n_c[k] * D[c, k]
    De = De_num / (n_total * (n_total - 1))

    if De == 0:
        return 1.0
    return 1.0 - Do / De


# ---------------------------------------------------------------------------
# Quadratically weighted Cohen's kappa
# ---------------------------------------------------------------------------
def weighted_cohen_kappa(y1, y2, n_categories=None):
    """
    Quadratically weighted Cohen's kappa for two raters on an ordinal scale.

    Weights: w_ij = (i - j)^2 / (G - 1)^2, matching Eq. (A.3).
    """
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    lo = min(y1.min(), y2.min())
    hi = max(y1.max(), y2.max())
    cats = np.arange(lo, hi + 1)
    G = len(cats) if n_categories is None else n_categories
    idx = {c: i for i, c in enumerate(cats)}

    O = np.zeros((len(cats), len(cats)))
    for a, b in zip(y1, y2):
        O[idx[a], idx[b]] += 1
    N = O.sum()
    O = O / N

    r = O.sum(axis=1)
    c = O.sum(axis=0)
    E = np.outer(r, c)

    W = np.zeros((len(cats), len(cats)))
    denom = (G - 1) ** 2
    for i in range(len(cats)):
        for j in range(len(cats)):
            W[i, j] = (cats[i] - cats[j]) ** 2 / denom

    num = (W * O).sum()
    den = (W * E).sum()
    if den == 0:
        return 1.0
    return 1.0 - num / den


# ---------------------------------------------------------------------------
# Composite JCI, gate, and QTV
# ---------------------------------------------------------------------------
def jci(alpha_intra, kappa_w):
    return alpha_intra * kappa_w


def phi(jci_value, tau=0.5):
    return max(0.0, (jci_value - tau) / (1.0 - tau))


def qtv(delta_T_hours, cost_per_hour, jci_value, tau=0.5):
    return delta_T_hours * cost_per_hour * phi(jci_value, tau)


def decision_band(jci_value):
    if jci_value >= 0.70:
        return "adequate"
    if jci_value >= 0.50:
        return "hybrid"
    return "withhold"


# ---------------------------------------------------------------------------
# Self-test on the paper's synthetic Table B.3 (sanity check)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    human = [3,4,2,5,3,4,6,2,3,5,4,3,4,5,2,6,3,4,3,5]
    ai    = [3,4,3,5,3,3,6,2,4,5,4,3,5,5,2,5,3,4,3,6]
    kw = weighted_cohen_kappa(human, ai)
    print("Synthetic Table B.3 kappa_w =", round(kw, 3), "(paper reports 0.895)")
