# flow-eeg-ml

Detecting the flow state from EEG, heart and breathing signals recorded during video-game play.
Built on the data of Khoshnoud, Alvarez Igarzábal & Wittmann (2026), *Brain Topography* 39:93.

**Status (14 Oct 2026):** analysis complete for 40 participants; production components (CLI, API,
Docker, CI) not yet built. See [MODEL_CARD.md](MODEL_CARD.md) for intended use and limitations.

## Summary

| Question | Result |
|---|---|
| Do the paper's microstate results replicate with this pipeline? | Yes: 20 of 24 significance results match the paper's Table 1. |
| Can flow be detected in a person the model has never seen? | No. All models stay at chance once time in session is controlled for. |
| Can flow be told apart from frustration within one person, after calibration? | The flow and frustration segments are separated in 75% of paired comparisons (chance 50%). |
| Which signals point to flow in most people? | Higher posterior theta power and steadier breathing; at group level also lower HF heart-rate variability. |

The main limitation: each person has one continuous flow segment and one frustration segment, so
part of the within-person separability may reflect differences between recording periods rather than
the states themselves (see [Limitations](#limitations)).

## Data

- **Study:** participants played *Thumper* for 25 minutes; EEG (32 channels, BrainVision, 1000 Hz),
  ECG and respiration were recorded.
- **Labels:** three 4-minute segments per participant: boredom, flow and frustration, taken from
  `data/raw/IntervalOnsets.xlsx`. Boredom is always the first segment; flow came before frustration
  in 25 of 40 participants. The remaining 13 minutes are unlabelled gameplay.
- **Participants:** 40 analysed. Participants 8 and 24 are excluded as in the paper; 36, 43 and 44
  are available only as EEGLAB files and not yet included.
- **Not in this repository:** raw and processed data (`data/` is git-ignored). Use is covered by the
  study's ethics approval (IGPP-2019-01), and public sharing of derived results (group-level results,
  figures and microstate maps) has been confirmed.

## Pipeline

**1. EEG cleaning** (`src/flowml/preprocess.py`, settings in `configs/default.yaml`)
- Online reference Fz added back; 1–40 Hz band-pass; resampled to 250 Hz.
- Bad channels: flat (< 0.5 µV), noisy (robust z > 8 in 20–40 Hz) or poorly correlated (max r < 0.4),
  at most 4 per participant, interpolated.
- Artifact subspace reconstruction (cutoff 20); extended Infomax ICA with ICLabel, removing eye,
  muscle, heart, line-noise and channel-noise components with p ≥ 0.8; average reference.

**2. Features**
- **Microstates** (`microstates.py`, `ml_features.py`): Cartool-matched procedure (spatial filter,
  GFP peaks, modified k-means, k = 6, polarity ignored; individual → per-condition group → combined
  maps). Maps are rebuilt in every cross-validation fold from training participants only.
  24 parameters per window: GEV, mean duration, occurrence and coverage of maps A–F.
- **Heart and breathing** (`physio.py`): R-peaks with neurokit2, implausible intervals rejected
  (outside 0.3–2.0 s or > 20% from the local median). Mean heart rate, RMSSD, SDNN, pNN50, ln LF,
  ln HF; breathing rate, amplitude and rate variability.
- **EEG frequency and complexity** (`spectral.py`): relative theta, alpha and beta power (up to 30 Hz)
  in 5 regions, frontal-midline theta, frontal alpha asymmetry, aperiodic exponent (fooof),
  permutation entropy and Lempel-Ziv complexity. 32 features; 26 without the temporal electrodes.
- **Raw EEG** for EEGNet (`eegnet.py`): 4-s windows at 128 Hz.

**3. Evaluation**
- **Across people:** 5-fold cross-validation grouped by participant, so a test participant is never
  seen in training. Balanced accuracy per participant, then averaged.
- **Within people:** each 4-minute segment is split into three 60-s blocks with 30-s gaps. Models are
  trained on 2 + 2 blocks and tested on the held-out 1 + 1 (all 9 combinations). The score is
  paired accuracy: is the flow block ranked above the frustration block?
- **Controls for time in session:** a time-only baseline, results split by condition order, and an
  order-balanced score on which a model that only tracks time scores exactly 0.5.
- **Significance:** permutation tests (labels shuffled within participant), sign tests across
  participants.

## Results

### 1. Replication of the paper
Fitting the paper's Cartool maps to the paper's cleaned data reproduces 20 of 24 significance results,
including the flow effects (map E lower; B and F higher; C lower). A cross-fit of every condition's
maps to every condition's EEG showed that the parameters depend mainly on which map set is fitted
(partial η² ≈ 0.5) rather than on which condition the EEG comes from (≈ 0.03).

### 2. Flow vs non-flow in new people (30-s chunks)

| Features | Balanced accuracy |
|---|---|
| Microstates (logistic regression, random forest, several variants) | 0.52–0.54 |
| Tuned random forest + SHAP top 8 | 0.54 |
| EEGNet on raw EEG | 0.54 |
| Heart + breathing | 0.60 (p = 0.015) |
| Time in session only | 0.71 |

Physiology is above chance but below the time-only model; most of its gain comes from separating
flow from boredom, which is always the first segment. EEGNet learns the training participants but its
validation loss rises from the first epochs (`reports/eegnet_loss_curves.png`).

### 3. Flow vs frustration in new people (120-s windows)

Order-balanced paired accuracy (chance and time-only = 0.50):

| Features | Score | p |
|---|---|---|
| Heart + breathing | 0.57 | 0.22 |
| Microstates | 0.58 | 0.20 |
| EEG frequency | 0.65 | 0.095 |
| EEG frequency + complexity | 0.67 | 0.065 |

None is significant. The frequency models gain mainly in participants whose flow segment came first;
theta power falls over the session, and participants with flow second are at chance (0.53).

### 4. Flow vs frustration within people (main result)

Paired accuracy over 40 participants, temporal EEG features excluded (possible muscle activity):

| Features | Paired accuracy |
|---|---|
| Heart + breathing (9) | 0.71 |
| EEG frequency + complexity (26) | 0.71 |
| Both (35) | 0.75 |

With all EEG features, including temporal sites, the combined score is 0.74, so the result does not
depend on the temporal electrodes.

SHAP analysis of the within-person models (`reports/within_person_shap_*_notemporal.png`):
- The most important features (breathing amplitude, heart rate, frontal and parietal complexity,
  occipital aperiodic exponent) push toward flow in some people and toward frustration in others:
  the strongest cues are individual.
- Two cues point the same way in most people: higher posterior theta power pushes toward flow
  (central and occipital 29/40, parietal 28/40; sign test p = 0.006–0.017, uncorrected), and higher
  breathing-rate variability pushes toward frustration (27/40, p = 0.04).

### 5. Group-level physiology (each participant's flow vs frustration average)

| Measure | Participants | Sign test |
|---|---|---|
| HF heart-rate variability lower in flow | 30 / 40 | p = 0.002 |
| Breathing-rate variability lower in flow | 29 / 40 | p = 0.006 |
| Occipital theta power higher in flow | 31 / 40 | p = 0.0007 |

All three point the same way whether flow came before or after frustration. HF was computed on 2-minute windows; on fixed 120-s windows the
count is 26/40. Lower HF variability in flow is consistent with reduced parasympathetic activity
reported in Khoshnoud et al. (2022).

## Limitations

- **Time in session.** Boredom is always first and flow precedes frustration in 25 of 40 participants.
  Many signals drift over a session (theta falls, alpha rises), so time can mimic state effects. Results
  above are reported with time and order controls.
- **One segment per state.** Each state is a single continuous 4-minute recording, so any two
  segments of the same session differ somewhat. Two unlabelled gameplay periods of the same
  participants were separated at a similar rate (0.73 vs 0.75). Confirming a flow-specific marker needs
  repeated flow and frustration periods per participant, ideally across sessions.
- **Sample size.** With 40 participants, effects around 60% accuracy cannot be confirmed; the direction
  results for posterior theta do not survive a strict correction for 35 features.
- **Segment selection.** Segments were chosen as the clearest examples of each state; continuous
  real-world detection would be harder.
- **Muscle activity.** Temporal electrodes are excluded from the main within-person analysis; frontal
  electrodes can also carry muscle and eye activity.

## Repository layout

```
configs/default.yaml     all settings (data paths, preprocessing, microstates, CV, EEGNet)
src/flowml/              library code (preprocessing, features, models, evaluation)
scripts/                 one script per analysis step (see below)
tests/                   unit tests (pytest)
reports/                 figures
templates/               microstate maps (Cartool group maps of the paper and derived templates)
data/                    raw and processed data (git-ignored)
```

## Reproducing the analyses

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

Run in this order (each script's docstring lists its outputs):

| Step | Script |
|---|---|
| Clean EEG | `python scripts/preprocess_all.py` |
| Time-only baseline | `python scripts/time_baseline.py` |
| Paper replication | `python scripts/replicate_with_paper_maps.py`, `python scripts/crossfit_check.py` |
| Microstate features | `python scripts/microstate_features.py python` |
| Flow vs non-flow (microstates) | `python scripts/flow_vs_nonflow_undersampled.py`, `python scripts/flow_vs_nonflow_rf_shap.py --n-perm 0` |
| EEGNet | `python scripts/flow_vs_nonflow_eegnet.py`, `python scripts/plot_eegnet_history.py` |
| Heart + breathing features | `python scripts/physio_features.py`, `python scripts/physio_features.py --window-s 120` |
| Flow vs non-flow (physiology) | `python scripts/flow_vs_nonflow_physio.py`, `python scripts/physio_vs_time_check.py` |
| EEG frequency + complexity | `python scripts/eeg_spectral_features.py` |
| Flow vs frustration, new people | `python scripts/flow_vs_frustration.py`, `python scripts/flow_vs_frustration_120s.py` |
| Flow vs frustration, within people | `python scripts/physio_full_signals.py`, `python scripts/within_person.py`, `python scripts/within_person_shap.py` |

Known gap: `microstate_features.py` reads reference maps and individual maps from `data/processed/`
(`templates_cartool.npz`, `indiv_cartool.pkl`) that were produced during the exploratory phase; a
script that regenerates them is still to be added. `microstate_classify.py`,
`microstate_permutation.py` and `flow_vs_nonflow.py` are superseded by the scripts above.

## Reference

Khoshnoud, S., Alvarez Igarzábal, F., & Wittmann, M. (2026). *Brain Topography*, 39, 93.
