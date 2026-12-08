"""Agreement between two classifications of the same patients.

Used for the onset contexts against the two-question bedside rule (agreement
and Cohen's kappa) and against published classifications at onset (adjusted Rand
index, bias-corrected Cramer's V and the observed-to-expected enrichment of
every pair of classes).

Usage
    python -m downstream.onset_context.classification_agreement \\
        --table onset_classes.parquet --reference context --other rule_group [--by set] --output tables/

The table holds one row per patient with the two classifications as integer
codes (negative or missing codes mark patients who cannot be assigned).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ..statistics.bootstrap import REPEATS, SEED


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cramers_v_bias_corrected(x, y) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013); Pearson chi-square without continuity correction."""
    xi = np.unique(x, return_inverse=True)[1]
    yi = np.unique(y, return_inverse=True)[1]
    tab = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(tab, (xi, yi), 1)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return np.nan
    n = tab.sum()
    expected = np.outer(tab.sum(1), tab.sum(0)) / n
    chi2 = float(((tab - expected) ** 2 / expected).sum())
    r, k = tab.shape
    phi2c = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    den = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / den)) if den > 0 else np.nan


def association(reference: np.ndarray, other: np.ndarray) -> dict:
    """Adjusted Rand index and bias-corrected Cramer's V with patient-bootstrap 95% intervals."""
    n = len(reference)
    rng = np.random.default_rng(SEED)
    bs_ari, bs_v = np.empty(REPEATS), np.empty(REPEATS)
    for b in range(REPEATS):
        ii = rng.integers(0, n, n)
        bs_ari[b] = adjusted_rand_score(reference[ii], other[ii])
        bs_v[b] = cramers_v_bias_corrected(other[ii], reference[ii])
    return {"n": n, "ari": adjusted_rand_score(reference, other), "ari_ci_lower": np.nanquantile(bs_ari, 0.025),
            "ari_ci_upper": np.nanquantile(bs_ari, 0.975), "cramers_v": cramers_v_bias_corrected(other, reference),
            "cramers_v_ci_lower": np.nanquantile(bs_v, 0.025), "cramers_v_ci_upper": np.nanquantile(bs_v, 0.975)}


def label_agreement(reference: np.ndarray, other: np.ndarray, n_classes: int) -> dict:
    """Proportion with the same label (Wilson interval) and Cohen's kappa; needs a shared label set."""
    tab = np.zeros((n_classes, n_classes))
    np.add.at(tab, (other, reference), 1)
    k, n = int(np.trace(tab)), int(tab.sum())
    lo, hi = wilson_interval(k, n)
    po = np.trace(tab) / tab.sum()
    pe = (tab.sum(0) * tab.sum(1)).sum() / tab.sum() ** 2
    return {"n_agree": k, "agreement": k / n, "agreement_ci_lower": lo, "agreement_ci_upper": hi,
            "kappa": (po - pe) / (1 - pe)}


def enrichment(reference: np.ndarray, other: np.ndarray) -> pd.DataFrame:
    """Share of each reference class falling in each class of the other classification, and
    log2 of the observed-to-expected count (expected from the row and column totals)."""
    tab = pd.crosstab(pd.Series(reference, name="reference"), pd.Series(other, name="other"))
    expected = np.outer(tab.sum(1), tab.sum(0)) / tab.to_numpy().sum()
    rows = []
    for i, r in enumerate(tab.index):
        for j, c in enumerate(tab.columns):
            n = int(tab.iloc[i, j])
            rows.append({"reference": r, "other": c, "n": n, "share_of_reference": n / tab.iloc[i].sum(),
                         "log2_observed_to_expected": float(np.log2(n / expected[i, j])) if n > 0 else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Agreement between two classifications")
    parser.add_argument("--table", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--other", required=True)
    parser.add_argument("--by", default=None, help="column that splits the analysis (for example the data set)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    table = pd.read_parquet(args.table)
    groups = [("all", table)] if args.by is None else list(table.groupby(args.by))
    summary, cells = [], []
    for name, g in groups:
        g = g.loc[g[args.reference].notna() & g[args.other].notna()]
        g = g.loc[(g[args.reference] >= 0) & (g[args.other] >= 0)]
        ref, oth = g[args.reference].to_numpy(int), g[args.other].to_numpy(int)
        row = {"group": name, **association(ref, oth)}
        if set(np.unique(oth)) <= set(np.unique(ref)):
            row.update(label_agreement(ref, oth, int(ref.max()) + 1))
        summary.append(row)
        cells.append(enrichment(ref, oth).assign(group=name))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(output / "classification_agreement.csv", index=False)
    pd.concat(cells, ignore_index=True).to_csv(output / "classification_enrichment.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
