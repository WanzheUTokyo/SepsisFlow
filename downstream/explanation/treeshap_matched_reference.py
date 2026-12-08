"""TreeSHAP of the 24-h risk with a reference matched on the ICU hour.

The 24-h output is attributed to the 1,710 inputs on the log-odds scale with the
exact interventional algorithm of TreeSHAP. Every explained scoring hour is
compared with development-set scores at the same whole hour since ICU admission.
The attribution of a concept is the sum over its member inputs
(``input_concepts.csv``: seven organ concepts, ICU time, observation process,
static context, fluid therapy, fluid removal, vasopressors and the event-stream
representation).

Usage
    python -m downstream.explanation.treeshap_matched_reference \\
        --target validation_inputs --target-embeddings validation_embeddings.npy \\
        --reference development_inputs --reference-embeddings development_embeddings.npy \\
        --processes 16 --output shap_tables/

The ``index.parquet`` of both input directories must also hold ``hours_in_icu``;
that of the target directory ``time_to_event`` and ``event_type`` (1 = sepsis onset).
The study used SHAP 0.48.0 compiled with double-precision accumulation; with the
standard build the attributions agree to single precision.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sepsisflow.constants import WEIGHTS_DIR
from sepsisflow.models.risk_branch import RiskBranch

from .explained_rows import cases_with_early_and_late_scores, explained_rows, load_frame, matched_controls
from .matched_reference import N_REFERENCE_ROWS, attribute, model_inputs, reference_rows
from .summaries import ranking, within_patient_change

ORGAN_CONCEPTS = ["respiratory_physiology_support", "metabolism_inflammation", "neurology", "circulation", "kidney",
                  "blood_coagulation", "liver"]


def main() -> None:
    parser = argparse.ArgumentParser(description="ICU-hour-matched interventional TreeSHAP of the 24-h risk")
    parser.add_argument("--target", required=True, help="scoring inputs to explain (validation set in the study)")
    parser.add_argument("--target-embeddings", required=True)
    parser.add_argument("--reference", required=True,
                        help="scoring inputs of the reference population (development set)")
    parser.add_argument("--reference-embeddings", required=True)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--n-reference", type=int, default=N_REFERENCE_ROWS)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    weights_dir = Path(args.weights) if args.weights else WEIGHTS_DIR / "risk_branch"
    model = RiskBranch.from_pretrained(weights_dir)
    model_file = str(weights_dir / model.config["boosters"]["24"]["file"])
    concepts = pd.read_csv(Path(__file__).resolve().parent / "input_concepts.csv")
    names = sorted(concepts.concept.unique())
    onehot = np.zeros((len(concepts), len(names)))
    onehot[np.arange(len(concepts)), [names.index(c) for c in concepts.concept]] = 1.0
    icu_inputs = np.flatnonzero(concepts.concept.to_numpy() == "icu_time")

    t_inputs, v = load_frame(args.target)
    r_inputs, r = load_frame(args.reference)
    t_emb = np.load(args.target_embeddings, mmap_mode="r")
    r_emb = np.load(args.reference_embeddings, mmap_mode="r")

    rows, case_scores, case_stays = explained_rows(v)
    within = cases_with_early_and_late_scores(case_scores)
    pairs = matched_controls(v, case_scores, within)
    non = v[v.event_type.isin([0, 2])]
    last_needed = pairs.groupby("control_stay").index_hour.max()
    control_scores = non[non.stay_id.isin(last_needed.index)]
    needed_until = last_needed.loc[control_scores.stay_id].to_numpy()
    control_scores = control_scores[control_scores.hours_in_icu.to_numpy(float) < needed_until]
    within_scores = case_scores[case_scores.stay_id.isin(within)]
    target = np.unique(np.concatenate([rows.row.to_numpy(), within_scores.row.to_numpy(),
                                       control_scores.row.to_numpy()]))
    hours = v.icu_hour.to_numpy()[target]

    refs = reference_rows(r.icu_hour.to_numpy(), np.unique(hours), args.n_reference)
    ref_union = np.unique(np.concatenate(list(refs.values())))
    XR = model_inputs(model, r_inputs, r_emb, ref_union)
    reference = {h: XR[np.searchsorted(ref_union, rr)] for h, rr in refs.items()}
    X = model_inputs(model, t_inputs, t_emb, target)
    for h, R in reference.items():      # ICU-time inputs must agree between a row and its reference rows
        ix = np.flatnonzero(hours == h)
        if np.abs(X[ix][:, icu_inputs][:, None, :] - R[:, icu_inputs][None, :, :]).max() != 0.0:
            raise ValueError(f"ICU-time inputs differ between target and reference rows at hour {h}")

    phi, fx, base = attribute(model_file, X, hours, reference, processes=args.processes)
    additivity = float(np.abs(phi.sum(1) + base - fx).max())
    icu_attribution = float(np.abs(phi[:, icu_inputs]).max())
    concept_phi = phi @ onehot

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pos = np.searchsorted(target, rows.row.to_numpy())
    is_case = rows.kind.str.startswith("sepsis").to_numpy()
    p_rows = phi[pos]
    inputs_table = pd.DataFrame({
        "input": concepts.input_name.to_numpy(), "label": concepts.label.to_numpy(),
        "concept": concepts.concept.to_numpy(),
        "mean_abs_shap_all": np.abs(p_rows).mean(0), "mean_abs_shap_cases": np.abs(p_rows[is_case]).mean(0),
        "mean_abs_shap_noncases": np.abs(p_rows[~is_case]).mean(0), "mean_signed_shap_all": p_rows.mean(0),
        "mean_signed_shap_cases": p_rows[is_case].mean(0)})
    inputs_table["rank_all"] = inputs_table.mean_abs_shap_all.rank(ascending=False, method="first").astype(int)
    inputs_table["rank_cases"] = inputs_table.mean_abs_shap_cases.rank(ascending=False, method="first").astype(int)
    inputs_table.sort_values("rank_all").to_csv(output / "input_ranking.csv", index=False)
    pd.concat([ranking(concept_phi[pos], names, "concept").assign(rows="all explained rows"),
               ranking(concept_phi[pos][is_case], names, "concept").assign(rows="sepsis cases")]) \
        .to_csv(output / "concept_ranking.csv", index=False)

    organ = [names.index(c) for c in ORGAN_CONCEPTS]
    signals = {"physiology (sum of the seven organ concepts)": concept_phi[:, organ].sum(1),
               "observation process": concept_phi[:, names.index("observation_process")]}
    tables = []
    for label, signal in signals.items():
        value = pd.Series(signal, index=target)
        cf = within_scores[["stay_id", "hours_in_icu", "time_to_event"]].assign(
            value=value.loc[within_scores.row].to_numpy())
        kf = control_scores[["stay_id", "hours_in_icu"]].assign(value=value.loc[control_scores.row].to_numpy())
        tables.append(within_patient_change(cf, kf, pairs).assign(signal=label))
    pd.concat(tables, ignore_index=True).to_csv(output / "within_patient_change.csv", index=False)
    np.savez(output / "row_attributions.npz", row=target, concept=np.asarray(names), concept_shap=concept_phi,
             output_log_odds=fx, reference_mean_log_odds=base)
    print(f"explained rows {len(target)}; cases {len(case_stays)}; matched sets {pairs.case_stay.nunique()}; "
          f"additivity max |sum(phi) + mean f(reference) - f(x)| = {additivity:.2e}; "
          f"largest ICU-time attribution = {icu_attribution:.2e}")


if __name__ == "__main__":
    main()
