# flow-eeg-ml

Detecting the flow state from EEG, heart and breathing signals recorded during video-game play.
Built on the data of Khoshnoud, Alvarez Igarzábal & Wittmann (2026), *Brain Topography* 39:93.

**Status (19 Oct 2026):** analysis complete for 40 participants; production components (CLI, API,
Docker, CI) not yet built. See [MODEL_CARD.md](MODEL_CARD.md) for intended use and limitations.

## Summary

| Question | Result |
|---|---|
| Do the paper's microstate results replicate with this pipeline? | Yes: 20 of 24 significance results match the paper's Table 1. |
| Can flow be detected in a person the model has never seen? | No. All models stay at chance once time in session is controlled for. |
| Can flow be told apart from frustration within one person, after calibration? | The flow and frustration segments are separated in 75% of paired comparisons (chance 50%). |
| Which signals point to flow in most people? | The most informative signals differ between people. Only steadier breathing (and, more weakly, higher posterior theta) points toward flow in most people, not significant after correction. |

The main limitation: each person has one continuous flow segment and one frustration segment, so
part of the within-person separability may reflect differences between recording periods rather than
the states themselves (see [Limitations](#limitations)).

## Data

- **Study:** participants played *Thumper* for 25 minutes; EEG (32 channels, BrainVision, 1000 Hz),
  ECG and respiration were recorded.
- **Labels:** three 4-minute segments per participant: boredom, flow and frustration, taken from
  `data/raw/IntervalOnsets.xlsx`. Boredom is always the first segment, so it would be confounded with
  time in session; it is left out of all classification analyses, which compare **flow vs
  frustration**. Flow came before frustration in 25 of 40 participants. The remaining 13 minutes are
  unlabelled gameplay.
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
  24 parameters per window: GEV, mean duration, occurrence and coverage of maps A–F. Maps are named
  by matching them to the paper's published Cartool maps, so the letters mean the same as in the paper.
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
- **Controls for time in session:** a time-only model, results split by condition order, and an
  order-balanced score on which a model that only tracks time scores exactly 0.5.
- **Significance:** permutation tests (labels shuffled within participant), sign tests across
  participants.

## Results

### 1. Replication of the paper
Fitting the paper's Cartool maps to the paper's cleaned data reproduces 20 of 24 significance results,
including the flow effects (map E lower; B and F higher; C lower). A cross-fit of every condition's
maps to every condition's EEG showed that the parameters depend mainly on which map set is fitted
(partial η² ≈ 0.5) rather than on which condition the EEG comes from (≈ 0.03).

### 2. Flow vs frustration in new people (120-s windows)

Order-balanced paired accuracy (chance and time-only = 0.50):

| Features | Score | p |
|---|---|---|
| Heart + breathing | 0.57 | 0.22 |
| Microstates | 0.58 | 0.20 |
| EEG frequency | 0.65 | 0.095 |
| EEG frequency + complexity | 0.67 | 0.065 |
| EEGNet on raw EEG (30-s chunks) | 0.63 | 0.15* |

\* sign test over participants (25 of 40 correct); the permutation test was not run for EEGNet
because each run takes about 80 minutes.

None is significant. EEGNet's validation loss rose from the first epochs in every fold, so the kept
models are barely trained (best epoch 1–2 of about 50; chunk balanced accuracy 0.54,
`reports/eegnet_loss_curves.png`). The frequency models gain mainly in participants whose flow segment came first;
theta power falls over the session, and participants with flow second are at chance (0.53).

### 3. Flow vs frustration within people

Paired accuracy over 40 participants, temporal EEG features excluded (possible muscle activity):

| Features | Paired accuracy | Participants above chance | p (vs 0.5) |
|---|---|---|---|
| Heart + breathing (9) | 0.71 | 31 / 40 | < 0.001 |
| EEG frequency + complexity (26) | 0.71 | 30 / 40 | < 0.001 |
| Both (35) | 0.75 | 34 / 40 | < 0.001 |

Wilcoxon signed-rank test over participants. The result holds in both order groups (combined
features: 0.74 with flow first, 0.76 with flow second).

With all EEG features, including temporal sites, the combined score is 0.74, so the result does not
depend on the temporal electrodes.

**What drives the per-person models** (SHAP: `scripts/within_person_shap.py`; sign stability:
`scripts/within_person_sign_stability.py`; figures `reports/within_person_shap*_notemporal.png`,
`reports/within_person_sign_stability_notemporal.png`)

Each per-person model is fitted on only 6 blocks with 35 features, so single weights are poorly
determined. To see which directions are reliable, each model was refitted on the 9 cross-validation
training sets; a feature's direction counted as stable in a person when all 9 refits agreed. Five
random-noise features were added as a reference: they were stable in at most 16 of 40 people.

- The most important features (breathing amplitude, heart rate, RMSSD, frontal Lempel-Ziv complexity,
  occipital aperiodic exponent) have stable directions in 22–27 participants, more than the noise
  features, but these directions split roughly evenly between flow and frustration (for example
  breathing amplitude 16 vs 11 people, heart rate 14 vs 13). The strongest cues are person-specific,
  and this is not explained by noise in the model weights.
- Only breathing-rate variability points the same way in most participants with a stable sign: higher
  variability pushes toward frustration in 18 of 22 (sign test p = 0.004, uncorrected). Posterior theta
  power tends to push toward flow (parietal 14 of 17, p = 0.013; occipital 14 of 19, p = 0.06), but its
  sign is stable in only 16–19 people, close to the noise level, and these features have low importance.
- None of these direction results survives correction for 35 features (FDR).
- Because each state is one continuous segment, the person-specific directions may reflect differences
  between the two recording periods rather than individual expressions of flow (see
  [Limitations](#limitations)).

### 4. Group-level physiology (each participant's flow vs frustration average)

| Measure | Participants | Sign test |
|---|---|---|
| HF heart-rate variability lower in flow | 30 / 40 | p = 0.002 |
| Breathing-rate variability lower in flow | 29 / 40 | p = 0.006 |
| Occipital theta power higher in flow | 31 / 40 | p = 0.0007 |

All three point the same way whether flow came before or after frustration. HF was computed on
2-minute windows; on fixed 120-s windows the count is 26/40. Lower HF variability in flow is consistent with reduced parasympathetic activity
reported in Khoshnoud et al. (2022).

## Limitations

- **Time in session.** Boredom is always first (and therefore excluded), and flow precedes frustration
  in 25 of 40 participants.
  Many signals drift over a session (theta falls, alpha rises), so time can mimic state effects. Results
  above are reported with time and order controls.
- **One segment per state.** Each state is a single continuous 4-minute recording, so any two
  segments of the same session may differ for reasons other than the state (slow drifts, electrode
  or posture changes). The within-person result shows that the flow and frustration segments can be
  told apart; it does not show that the separating features are specific to flow. Confirming a
  flow-specific marker needs repeated flow and frustration periods per participant, ideally across
  sessions.
- **Sample size.** With 40 participants, effects around 60% accuracy cannot be confirmed; the direction
  results of the per-person models do not survive correction (FDR) for 35 features.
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
| Microstate maps (individual and reference) | `python scripts/microstate_maps.py` |
| Paper replication | `python scripts/replicate_with_paper_maps.py`, `python scripts/crossfit_check.py` |
| Microstate features | `python scripts/microstate_features.py` |
| Heart + breathing features | `python scripts/physio_features.py`, `python scripts/physio_features.py --window-s 120` |
| EEG frequency + complexity | `python scripts/eeg_spectral_features.py` |
| Flow vs frustration, new people | `python scripts/flow_vs_frustration.py`, `python scripts/flow_vs_frustration_120s.py` |
| EEGNet, new people | `python scripts/flow_vs_frustration_eegnet.py`, `python scripts/plot_eegnet_history.py` |
| Flow vs frustration, within people | `python scripts/within_person.py`, `python scripts/within_person_shap.py`, `python scripts/within_person_sign_stability.py` |

## Reference

Khoshnoud, S., Alvarez Igarzábal, F., & Wittmann, M. (2026). *Brain Topography*, 39, 93.
