<h1 align="center">SepsisFlow</h1>

<p align="center">
  <b>An event-stream foundation model for continuous risk warning and trajectory modelling in ICU sepsis</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.13661"><img src="https://img.shields.io/badge/arXiv-2611.13661-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/python-3.10-3776ab.svg" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg" alt="PyTorch 2.5">
  <img src="https://img.shields.io/badge/LightGBM-4.6-2e8b57.svg" alt="LightGBM 4.6">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center">
  <img src="assets/sepsisflow_overview.png" alt="SepsisFlow overview" width="100%">
</p>

SepsisFlow follows one patient clock across the ICU stay. Before onset it scores the risk of sepsis every hour and raises
one alarm per stay; at onset it places the patient in an onset context; after onset it describes the early course of
organ support. Every input is a record that was already visible at the bedside at the time of the score, and the
antimicrobial orders and cultures that define sepsis onset enter no input.

This repository holds the **model and inference code** and the **downstream analysis code** of the paper. The
**frozen weights** are on Hugging Face: [`Wanzhe1/SepsisFlow`](https://huggingface.co/Wanzhe1/SepsisFlow).

## Contents

- [Highlights](#highlights)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Input format](#input-format)
- [Models](#models)
- [Downstream analyses](#downstream-analyses)
- [Reproducibility](#reproducibility)
- [Data availability](#data-availability)
- [Intended use](#intended-use)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Highlights

| Component | What it does | Model |
|---|---|---|
| **Event-stream encoder** | Reads up to 4,093 vital-sign, laboratory and blood-gas events of 31 concepts | CLMBR Mamba pretrained on 2.57 million structured health records (24 layers, 121 M parameters) |
| **Risk branch** | Hourly risk of first sepsis onset within 6, 12 and 24 h; one alarm per stay | Gradient-boosted trees on 1,678 hourly features and 32 encoder components |
| **Patient-state branch** | 256-dimensional patient state h(t) at every scoring hour | Tabular encoder and event-stream encoder fused by an element-wise gate, with a discrete-time competing-risk head |
| **Onset contexts** | Late ICU onset · Early onset, non-CVICU · Early onset, CVICU | Deep embedded clustering of the state at onset, consensus of five seeds |
| **Early courses** | De-escalating · Early ICU discharge · Persistent organ support | Bidirectional LSTM with attention pooling over the 72 h after onset |

Results reported in the paper: in MIMIC-IV the 24-h onset AUROC was 0.822 overall and 0.834 before in-ICU cultures and
antimicrobial orders; without retraining, the 6-h and 24-h AUROCs across 22 eICU-CRD hospitals were 0.738 and 0.688;
the onset state raised the AUROC of a bedside model for 28-day in-hospital death from 0.786 to 0.835.

## Repository layout

```
SepsisFlow
├── assets/                           overview figure
├── sepsisflow/                       models and inference (Python package)
│   ├── constants.py                  shared constants, the 31 event concepts, ICU-time channel
│   ├── models/
│   │   ├── event_encoder/            CLMBR Mamba over the event stream
│   │   │   ├── mamba.py              encoder that returns the event representation e(t)
│   │   │   └── recurrent.py          one-token recurrent step: a whole stay in one causal pass
│   │   ├── risk_branch/              gradient-boosted trees on hourly features and event components
│   │   │   ├── event_pca.py          32 principal components of e(t)
│   │   │   ├── input_layout.py       order of the 1,710 inputs
│   │   │   ├── model.py              the frozen risk branch
│   │   │   ├── calibration.py        Platt scaling with the frozen calibrators
│   │   │   └── alarm.py              first-crossing alarm rule
│   │   ├── patient_state/            patient state h(t)
│   │   │   ├── layers.py             tabular encoder, event projector, gated fusion, horizon head
│   │   │   ├── competing_risk.py     discrete-time competing-risk head
│   │   │   └── network.py            the patient-state network
│   │   ├── onset_context/            clustering of the patient state at onset
│   │   │   ├── network.py            projection network, decoder, cluster head
│   │   │   ├── consensus.py          assignment to the consensus of the five seed models
│   │   │   ├── assigner.py           frozen assignment from the released weights
│   │   │   └── bedside_rule.py       two-question bedside rule
│   │   ├── early_course/             clustering of the 72-h trajectory after onset
│   │   │   ├── network.py            BiLSTM encoder with attention pooling, decoder, cluster head
│   │   │   └── assigner.py           frozen assignment from the released weights
│   │   └── clustering.py             Student-t soft assignment shared by both clustering models
│   └── inference/                    command-line pipelines
│       ├── inputs.py                 model-ready scoring inputs
│       ├── feature_frame.py          recorded feature values → model-ready hourly feature frame
│       ├── event_tokens.py           event tokeniser, visible-event ranges
│       ├── event_embeddings.py       scoring inputs → event representation e(t)
│       ├── risk.py                   e(t) → hourly risk, calibrated risk, alarms
│       ├── patient_state.py          scoring inputs → patient state h(t)
│       ├── onset_context.py          h at onset → onset context
│       └── early_course.py           post-onset trajectory → early course
├── weights/                          frozen weights, downloaded from Hugging Face (see Installation)
├── downstream/                       analysis code behind the results (Python package and R scripts)
│   ├── statistics/                   patient bootstrap, discrimination metrics, tests, logistic read-outs
│   ├── early_warning/                discrimination, alarms, calibration, net benefit, bedside scores
│   ├── explanation/                  TreeSHAP with an ICU-hour-matched reference
│   ├── onset_context/                agreement with other classifications, onset-state increment
│   ├── early_course/                 course anticipation, state trajectories, organ dysfunction
│   ├── prognosis/                    cumulative incidence and Cox models (R)
│   └── external_validation/          frozen-parameter evaluation on an external database
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/WanzheUTokyo/SepsisFlow.git
cd SepsisFlow
conda create -n sepsisflow python=3.10 -y
conda activate sepsisflow
pip install -r requirements.txt
```

The risk branch, the onset contexts and the early courses run on CPU. The event-stream encoder and the patient-state
network need a CUDA GPU with the `mamba-ssm` and `causal-conv1d` kernels. The prognosis scripts need R (≥ 4.4) with
`survival`, `cmprsk` and `data.table`.

**Weights.** All frozen weights and inference parameters are in the Hugging Face repository
[`Wanzhe1/SepsisFlow`](https://huggingface.co/Wanzhe1/SepsisFlow). Access is gated because the weights include the
CLMBR Mamba encoder of the Stanford Shah Lab, whose access conditions ask every user to be credentialed. Accept the
conditions on the model page, which are those of the base model (a CITI training certificate, agreement to the EHRSHOT
Credentialed Health Data License, non-commercial use); access is granted automatically. Then download the weights into
`weights/`:

```bash
hf auth login          # huggingface-cli login with huggingface_hub < 0.34
hf download Wanzhe1/SepsisFlow --local-dir weights
```

To keep the weights elsewhere, set the environment variable `SEPSISFLOW_WEIGHTS` to that directory.

## Quick start

### Command line

```bash
INPUTS=path/to/scoring_inputs            # see "Input format"

# 1. Event representation e(t) of every scoring hour (frozen encoder)
python -m sepsisflow.inference.event_embeddings --inputs $INPUTS --output out/event_embeddings.npy

# 2. Hourly risk within 6 / 12 / 24 h, calibrated risk and one alarm per stay
python -m sepsisflow.inference.risk --inputs $INPUTS --embeddings out/event_embeddings.npy --output out/risk.parquet

# 3. Patient state h(t) at every scoring hour
python -m sepsisflow.inference.patient_state --inputs $INPUTS --output out/patient_state.npz

# 4. Onset context from the state at the last scoring hour before onset (states of the pre-onset hours of sepsis cases)
python -m sepsisflow.inference.onset_context --states out/patient_state.npz --output out/onset_contexts.parquet

# 5. Early course from the 72-h trajectory after onset
python -m sepsisflow.inference.early_course --trajectories traj.npy --valid valid_hours.npy --output out/early_courses.parquet
```

### Python

```python
import numpy as np
from sepsisflow.inference.inputs import ScoringInputs
from sepsisflow.models import RiskBranch, OnsetContextAssigner, EarlyCourseAssigner

inputs = ScoringInputs.load("path/to/scoring_inputs")
embeddings = np.load("out/event_embeddings.npy")                  # [n, 768]

risk_branch = RiskBranch.from_pretrained()                        # weights/risk_branch
risk = risk_branch.predict(inputs.features, inputs.icu_time, embeddings)   # {6: ..., 12: ..., 24: ...}
alarms = risk_branch.alarms(inputs.stay_id, inputs.pred_index, risk[24])   # {stay_id: row of the first alarm}

contexts = OnsetContextAssigner.from_pretrained().assign(h_at_onset)       # h_at_onset: [n_cases, 256]
courses = EarlyCourseAssigner.from_pretrained().assign(trajectories, valid_hours)
```

The encoder and the patient-state network are built from `weights/model.safetensors`:

```python
from sepsisflow.models import EventStreamEncoder, PatientStateNetwork
encoder = EventStreamEncoder().cuda()                    # frozen encoder of the risk branch
model = PatientStateNetwork.from_pretrained().cuda()     # complete patient-state network
```

## Input format

A directory of scoring inputs holds one row per scoring hour. Scores are made at every whole hour after ICU admission
up to, but excluding, the earliest of onset, ICU death and ICU discharge.

| File | Content |
|---|---|
| `features.npy` | `float32 [n, 1696]` hourly clinical feature frame, imputed, clipped and standardised with the development-set parameters in `weights/hourly_features` (`sepsisflow.inference.feature_frame.model_ready_features` applies them) |
| `index.parquet` | `stay_id`, `pred_index`, `hours_in_icu`, and `event_start`, `event_stop`: the half-open range in `tokens.npy` of the events of the stay visible at the scoring hour |
| `tokens.npy` | `int32 [n_events]` event tokens of all stays, each stay contiguous and ordered by visibility time |
| `token_meta.json` | `cls_id`, `bos_id`, `eos_id`, `pad_id` of the tokeniser |

**Visibility rule.** A record enters at its visibility time, the later of its measurement time and its entry time
(laboratory tests: result time); an event is visible at a scoring hour when its visibility time is strictly earlier.
`sepsisflow.inference.event_tokens` provides `EventTokeniser` (concept code and value → token of the pretrained
tokeniser) and `visible_event_ranges` (visibility times → `event_start`, `event_stop`).

**Early courses.** The trajectory tensor is `float32 [n, 72, 258]` (55 concepts) with a boolean valid-hour mask
`[n, 72]`; the channel layout and the standardisation are in `weights/early_course/input_channels.json` and
`weights/early_course/trajectory_preprocessing.json`.

## Models

The paths below are those of the downloaded `weights/` directory.

### Hourly feature frame · `weights/hourly_features`

| File | Content |
|---|---|
| `feature_names.json` | Names of the 1,696 columns of the model-ready frame: 1,065 hourly features and 631 missing-value indicators |
| `feature_preprocessing.csv` | For each hourly feature: imputation value, clipping bounds, mean and standard deviation of the development set, and whether a missing-value indicator follows |
| `categorical_vocabularies.json` | Categories of sex, admission source, ICU type and ventilator mode |

The frame is shared by the risk branch and the patient-state branch.

### Risk branch · `weights/risk_branch`

| File | Content |
|---|---|
| `lightgbm_onset_within_{6,12,24}h.txt` | One LightGBM classifier per horizon (1,710 inputs) |
| `event_pca32.npz` | Mean and loadings of the 32 principal components of the encoder representation (84.3% of the variance) |
| `empty_sequence_representation.npy` | Representation of the empty event sequence, used for scoring hours before the first visible event |
| `config.json` | Input layout, LightGBM settings, Platt scaling parameters, alarm threshold |

The 1,710 inputs are 1,677 hourly features (the frame without 19 respiratory-support level features), the ICU-time
channel `log1p(clip(t, 0, 72)) / log1p(72)` and the 32 encoder components. The alarm threshold on the uncalibrated
24-h output is 0.187 (0.191 after calibration), fixed at 0.31 first alarms per patient-day.

### Event-stream encoder and patient-state branch · `weights/`

| File | Content |
|---|---|
| `model.safetensors` | The event-stream encoder and the patient-state network in one file (534 MB) |
| `config.json` | Tensor groups, architecture of the patient-state network and the settings under which it was fitted |
| `mamba_config.json` | Configuration of the Mamba encoder |
| `tokenizer_config.json` | Vocabulary and value bins of the CLMBR tokeniser |

`model.safetensors` holds three groups of tensors: `event_encoder.` is the CLMBR Mamba encoder as released by the
Stanford Shah Lab, which the risk branch uses frozen (121.1 M parameters); `patient_state.event_encoder.` holds its last
three blocks and final normalisation as fine-tuned with the patient-state network (11.3 M); `patient_state.` holds the
SepsisFlow modules of that network: tabular encoder, event projector, gated fusion, competing-risk head and direct
horizon head (1.0 M).

### Onset contexts · `weights/onset_context`

Five seed models (`clustering_seed{1..5}.safetensors`), the scaler of the onset state (`state_scaler.npz`) and, in
`config.json`, the table that maps the five seed labels to the consensus context. The two-question bedside rule
(`sepsisflow.models.two_question_rule`) asks whether onset occurred within 12 h of ICU admission and, if so, whether
the first ICU was the cardiac vascular ICU.

### Early courses · `weights/early_course`

`trajectory_clustering.safetensors` (sequence encoder, decoder and three cluster centres) with the input layout and
preprocessing statistics described above.

## Downstream analyses

The Python analyses run as modules from the repository root. Each entry point documents its inputs in its header and
writes aggregate tables only; `downstream/statistics` holds the tools they share.

| Question | Entry point | Paper |
|---|---|---|
| Discrimination, calibration, net benefit, alarm burden and lead time; detection at the alarm burden of NEWS2, qSOFA and SIRS | `downstream.early_warning.evaluate_risk` | Figs. 2–3 |
| Which inputs drive the 24-h risk, and how they change within a patient before onset | `downstream.explanation.treeshap_matched_reference` | Fig. 4 |
| Agreement of the onset contexts with the bedside rule and with published classifications | `downstream.onset_context.classification_agreement` | Fig. 5 |
| Prognostic information of the onset state beyond a bedside model | `downstream.onset_context.onset_state_increment` | Fig. 5 |
| Cumulative incidence of in-hospital death with live discharge as a competing event | `downstream/prognosis/cumulative_incidence.R` | Figs. 5–6 |
| Hazard ratios by early course and onset context (cause-specific Cox, Fine–Gray) | `downstream/prognosis/cause_specific_cox.R` | Fig. 6 |
| New organ dysfunction within 24 h from the patient state | `downstream.early_course.organ_dysfunction` | Fig. 6 |
| State trajectories and anticipation of the early course before onset | `downstream.early_course.state_trajectory_map`, `downstream.early_course.course_anticipation` | Fig. 6 |
| External validation with frozen parameters, bootstrap by hospital, local recalibration | `downstream.external_validation.evaluate_external` | External validation |

```bash
# Early-warning evaluation: thresholds and calibrators fixed on the development frame, replayed on the evaluation frame
python -m downstream.early_warning.evaluate_risk \
    --development dev_frame.parquet --evaluation test_frame.parquet \
    --predictions SepsisFlow=out/risk.parquet --output tables/early_warning

# ICU-hour-matched TreeSHAP of the 24-h risk
python -m downstream.explanation.treeshap_matched_reference \
    --target val_inputs --target-embeddings val_embeddings.npy \
    --reference dev_inputs --reference-embeddings dev_embeddings.npy --processes 16 --output tables/shap

# Hazard ratios by early course and onset context
Rscript downstream/prognosis/cause_specific_cox.R course_frame.csv context_frame.csv tables/cox
```

All confidence intervals are percentile intervals from 2,000 bootstrap replicates that resample whole patients; the
replicates are shared by all models, so the difference between two models is paired on the same replicates.

## Reproducibility

The released weights and code were checked against the outputs stored during the study.

| Check | Result |
|---|---|
| Risk branch on the stored validation representations | Identical to the stored predictions (largest difference 2 × 10⁻¹⁶) |
| Event tokeniser and visible-event ranges | Identical to the stored tokens and ranges |
| Event representation recomputed with both encoder paths | Within 2 × 10⁻³ of the stored half-precision values |
| Patient-state network | All 283 tensors identical to the training checkpoint; stored validation risks reproduced exactly at batch size 4 |
| Onset contexts | Seed labels and consensus contexts identical to the stored assignments |
| Early courses | Courses identical to the stored assignments |
| Downstream code | Stored tables reproduced: discrimination, alarms, calibration, net benefit, bedside scores, explanation, state analyses, survival models, external validation |

Two points matter when comparing numbers:

- **Precision.** The patient-state network runs under bfloat16 autocast; its output depends on batch layout and GPU at
  the level of 10⁻³ in probability and 10⁻² in the state. Representations are stored in half precision.
- **SHAP.** The study used SHAP 0.48.0 compiled with double-precision accumulation; the standard build agrees to
  single precision.

## Data availability

No patient-level data are included. MIMIC-IV (version 3.1) and the eICU Collaborative Research Database (version 2.0)
are available from [PhysioNet](https://physionet.org/) after credentialing and signing the data use agreement:
[MIMIC-IV](https://physionet.org/content/mimiciv/) · [eICU-CRD](https://physionet.org/content/eicu-crd/).
The CLMBR Mamba encoder was pretrained and released by the
[Stanford Shah Lab](https://huggingface.co/StanfordShahLab/mamba-tiny-4096-clmbr) under its licence.

## Intended use

SepsisFlow is released for research. It is not a medical device, has not been evaluated prospectively and must not be
used for clinical decisions.

## Citation

If you use SepsisFlow, please cite:

> Zhang, Y., Xu, W., Zhang, Z., Wu, J., Zhuang, Y., Loza, M., Yang, Y., & Nakai, K. (2026). SepsisFlow: an
> event-stream foundation model for continuous risk warning and trajectory modelling in ICU sepsis. *arXiv preprint*
> [arXiv:2611.13661](https://arxiv.org/abs/2611.13661).

```bibtex
@article{zhang2026sepsisflow,
  title   = {SepsisFlow: an event-stream foundation model for continuous risk warning and trajectory modelling in ICU sepsis},
  author  = {Zhang, Yawen and Xu, Wanzhe and Zhang, Zhenhua and Wu, Jinyu and Zhuang, Yizhou and Loza, Martin and
             Yang, Yitao and Nakai, Kenta},
  journal = {arXiv preprint arXiv:2611.13661},
  year    = {2026}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The weights on Hugging Face are shared under
CC BY-NC 4.0 for non-commercial use, with the access conditions of the base model of the encoder, the CLMBR Mamba of the
Stanford Shah Lab.

## Acknowledgements

SepsisFlow builds on the CLMBR Mamba encoder and the `hf-ehr` tokeniser of the Stanford Shah Lab
(Wornow et al., *Context Clues*, ICLR 2025), and on the MIMIC-IV and eICU-CRD databases.
