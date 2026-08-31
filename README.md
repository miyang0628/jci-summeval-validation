# JCI validation on public SummEval data

Replication materials for the public-data validation of the reproducibility
metrics in *"Measuring the Value of Generative-AI Automation in Regulatory
Qualitative Assessment: A Reproducibility-Centered Framework Applied to ESG
Safety & Health Rating."*

The paper's main worked example (Appendix B) is synthetic. This package shows
that the same metric machinery computes on **real ordinal-judgment data** and
that the reproducibility gate behaves as intended. It is a *methodological*
demonstration only: the SummEval judgment dimensions are not safety-health
grades, so these numbers say nothing about SH assessment quality.

## What is computed

For each SummEval quality dimension (coherence, consistency, fluency,
relevance) over 1600 model-summary units:

| Symbol | Definition here | Paper eq. |
|---|---|---|
| `alpha_intra` | ordinal Krippendorff's alpha across the 3 expert raters | (A.1)-(A.2) |
| `kappa_w`     | leave-one-expert-out quadratically weighted Cohen's kappa (each expert vs. the rounded-mean of the other two) | (A.3) |
| `JCI`         | `alpha_intra * kappa_w` | (A.4) / (1) |
| `phi(JCI)`    | `max(0, (JCI - tau)/(1 - tau))`, `tau = 0.5` | (A.7) |
| `QTV`         | `dT * c * phi(JCI)` applied to the paper's illustrative workload | (A.6) / (2) |

An expert-vs-crowd weighted kappa is also reported, purely as a contrast: the
SummEval crowd pool is documented to grade on a different distribution, and the
near-zero kappa it produces illustrates how the gate reacts to an ill-matched
reference rather than measuring genuine agreement.

## Files

- `jci_metrics.py` — self-contained implementation of ordinal Krippendorff
  alpha, quadratically weighted Cohen kappa, JCI, phi, and QTV. Running it
  reproduces the paper's synthetic Table B.3 kappa (0.895) as a unit check.
- `run_summeval_jci.py` — main analysis (leave-one-expert-out kappa).
- `download_data.sh` — fetches the annotation file from its canonical host.
- `requirements.txt` — numpy, pandas.
- `results_jci_summeval.csv`, `results_summary.json` — generated outputs.

## How to reproduce

```bash
pip install -r requirements.txt
bash download_data.sh          # fetches model_annotations.aligned.jsonl
python3 jci_metrics.py         # unit check against synthetic Table B.3
python3 run_summeval_jci.py # full validation + gate demonstration
```

## Data

SummEval human annotations, Fabbri et al. (2021), *SummEval: Re-evaluating
Summarization Evaluation*, TACL. Data released by the authors; see
<https://github.com/Yale-LILY/SummEval>. This repository does **not**
redistribute the annotation file — `download_data.sh` retrieves it from the
original host.

Expected file: `model_annotations.aligned.jsonl`
SHA-256: `f0d4166e0cdeb439b387c4449634b067b7e9f721b9ef4c2b722f6b7550d3d6ab`
(1600 records; 3 expert + 5 crowd ordinal 1-5 ratings on 4 dimensions).

## Result summary (leave-one-expert-out reference)

| dimension | alpha_intra | kappa_w | JCI | band |
|---|---|---|---|---|
| coherence | 0.554 | 0.619 | 0.343 | withhold |
| consistency | 0.796 | 0.906 | 0.722 | adequate |
| fluency | 0.588 | 0.754 | 0.443 | withhold |
| relevance | 0.397 | 0.524 | 0.208 | withhold |
| **pooled** | 0.695 | 0.762 | 0.530 | hybrid |

Applying the gate to the paper's illustrative workload
(`dT = 127.5 h`, `c = $40/h`) at the pooled `JCI = 0.530` gives
`phi = 0.059`, discounting the naive `$5,100` to `$301`.

The dimension-level spread (consistency reaches the *adequate* band while
relevance is *withhold*) reproduces, on real data, the paper's claim that
reproducibility differs across judgment types and must be reported per tier
rather than as a single aggregate.
