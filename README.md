# flow-eeg-ml

[![tests](https://github.com/Shiva-Khoshnoud/flow-eeg-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/Shiva-Khoshnoud/flow-eeg-ml/actions/workflows/tests.yml)

Detecting the flow state from EEG, heart and breathing signals recorded during video-game play.
Built on the data of Khoshnoud, Alvarez Igarzábal & Wittmann (2026), *Brain Topography* 39:93, collected within the EU Horizon 2020 project VIRTUALTIMES (grant agreement No 824128).
Developed with the help of AI-assisted coding (Claude Code).

**Status (27 Nov 2026):** analysis complete for 43 participants (participants 36, 43 and 44 added
on 26 Nov 2026 from their EEGLAB exports; all analyses rerun); per-person detector with a
command-line tool (`flowml`) and a local web service; tests run automatically on GitHub (CI), which
also builds and checks a Docker image of the web service. See [MODEL_CARD.md](MODEL_CARD.md) for intended use and limitations.

## Summary

| Question | Result |
|---|---|
| Do the paper's microstate results replicate with this pipeline? | Yes: every significant result of the paper's Table 1 is reproduced; 4 effects not significant in the paper are significant here. |
| Can flow be detected in a person the model has never seen? | Not reliably. One combined heart + breathing + EEG model is nominally above chance (0.68, p = 0.045, uncorrected; p = 0.31 after correction for the 7 feature sets); all others stay at chance once time in session is controlled for. |
| Can flow be told apart from frustration within one person, after calibration? | Yes: with 10-s windows of EEG, heart and breathing features, the flow and frustration segments are separated in 84% of paired comparisons (chance 50%; 38 of 43 participants above chance). |
| Which signals point to flow in most people? | None reliably: the most informative signals (heart rate, breathing, EEG complexity) differ in direction between people. Weak tendencies (higher central and occipital theta and steadier breathing in flow) do not survive correction. |

## Data

- **Study:** participants played *Thumper* for 25 minutes; EEG (32 channels, BrainVision, 1000 Hz),
  ECG and respiration were recorded.
- **Labels:** three 4-minute segments per participant: boredom, flow and frustration, taken from
  `data/raw/IntervalOnsets.xlsx`. Boredom is always the first segment, so it would be confounded with
  time in session; it is left out of all classification analyses, which compare **flow vs
  frustration**. Flow came before frustration in 27 of 43 participants. The remaining 13 minutes are
  unlabelled gameplay.
- **Participants:** 43 analysed. Participants 8 and 24 are excluded as in the paper.
- **Participants 36, 43 and 44:** their BrainVision recordings are not available. Their EEG comes
  from the study's EEGLAB exports (`.set`, 250 Hz, whole session), combined with the separately
  exported ECG and breathing signals (`.mat`, same length and sampling)
  (`src/flowml/eeglab_io.py`, `scripts/convert_eeglab_recordings.py`). The combined recording then
  goes through the same cleaning as all others. The route was checked on participants 1–5, for whom
  both formats exist:
  - same bad channels; ICA removed the same number of components in 4 of 5 (3 vs 4 in participant 1);
  - cleaned EEG: median channel correlation 0.996–1.000;
  - all 32 window features: within-person correlation ≥ 0.98 (RMSSD 0.996);
  - identical within-person paired accuracies.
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
  On 10-s windows (main within-person analysis): mean and SD of heart rate, RMSSD, breathing rate and
  amplitude, and breathing-rate variability on the surrounding 30 s (LF/HF need longer windows).
- **EEG frequency and complexity** (`spectral.py`): relative theta, alpha and beta power (up to 30 Hz)
  in 5 regions, frontal-midline theta, frontal alpha asymmetry, aperiodic exponent (fooof),
  permutation entropy and Lempel-Ziv complexity. 32 features; 26 without the temporal electrodes.
- **Raw EEG** for EEGNet (`eegnet.py`): 4-s windows at 128 Hz.

**3. Evaluation**
- **Across people:** 5-fold cross-validation grouped by participant, so a test participant is never
  seen in training. Balanced accuracy per participant, then averaged.
- **Within people:** each 4-minute segment is split into three 60-s blocks with 30-s gaps, and each
  block into six 10-s windows. Models are trained on the windows of 2 + 2 blocks and tested on the
  held-out 1 + 1 blocks (all 9 combinations). The score is paired accuracy: is the flow block ranked
  above the frustration block?
- **Controls for time in session:** a time-only model, results split by condition order, and an
  order-balanced score on which a model that only tracks time scores exactly 0.5.
- **Significance:** permutation tests (labels shuffled within participant), sign tests across
  participants.

## Results

### 1. Replication of the paper
Fitting the paper's Cartool maps to the paper's cleaned data (43 participants) reproduces every
significant result of the paper's Table 1, including the flow effects (map E lower; B and F higher;
C lower). No significant result of the paper is lost: all 15 significant effects are significant here
too, and 5 of the paper's 9 non-significant effects are also non-significant here. The other 4 (GEV of
map B; mean duration of maps A and D; occurrence of map D) are significant here but were not
significant in the paper.

### 2. Flow vs frustration in new people (120-s windows)

Order-balanced paired accuracy (chance and time-only = 0.50):

| Features | Score | p |
|---|---|---|
| Heart + breathing | 0.57 | 0.22 |
| Microstates | 0.53 | 0.40 |
| EEG frequency | 0.63 | 0.090 |
| EEG frequency + complexity | 0.54 | 0.27 |
| Heart + breathing + EEG frequency + complexity | 0.68 | 0.045 |
| EEGNet on raw EEG (30-s chunks) | 0.68 | 0.032* |

\* sign test over participants (29 of 43 correct), not a permutation test. The permutation test was
not run for EEGNet because each run takes about 50–80 minutes.

p-values are uncorrected (200 permutations). In the permutation test, a participant whose labels are
swapped also changes order group (corrected 27 Nov 2026; before, the p-values were slightly higher,
e.g. 0.055 instead of 0.045 for the best model).

Only the heart + breathing + EEG frequency + complexity model reaches p < 0.05 (p = 0.045), uncorrected
and near the edge for 200 permutations (8 of 200 shuffles scored at least as high). After correction
for the 7 permutation-tested feature sets (Benjamini-Hochberg) none is significant (all p ≥ 0.31).
The EEGNet result should not be read as a finding either, for four reasons:
- The kept models are barely trained. Validation loss rose from the first epochs in every fold, so
  the best epoch was 1–2 of about 50 (`reports/eegnet_loss_curves.png`).
- Its chunk balanced accuracy is at chance (0.51).
- It comes from a single run without a permutation test.
- It is one of about ten models compared, and its p-value is not corrected for that.

With 40 participants the same EEGNet setup gave 0.63 (p = 0.15).

The scores are unstable. With 40 participants the best model was EEG frequency + complexity (0.67,
p = 0.065); adding three participants moved it to 0.54. Some models gain mainly in participants whose
flow segment came first, because theta power falls over the session. For example, EEG frequency gives
0.70 with flow first and 0.56 with flow second. The heart + breathing + EEG model scores similarly in
both orders (0.67 / 0.69).

### 3. Flow vs frustration within people

**Main analysis: 10-s windows** (`scripts/within_person_10s.py`). Each 4-minute segment is split into
three 60-s blocks with 30-s gaps, and each block into six 10-s windows. Per participant, models are
trained on the 24 windows of 2 + 2 blocks and tested on the 12 windows of the held-out 1 + 1 blocks
(all 9 combinations); the 30-s gaps keep test windows away from training windows. Window scores are
averaged per block for the paired accuracy (is the flow block ranked above the frustration block?).

Features per window (32): mean heart rate, SD of heart rate, RMSSD, breathing rate and amplitude (on
the 10-s window), breathing-rate variability (on the surrounding 30 s, inside the block), and 26 EEG
frequency and complexity features (temporal electrodes excluded: possible muscle activity).
Model: standardisation + logistic regression (C = 0.1), fitted on each person's training windows only.

| Features | Paired accuracy | Participants above chance | p (vs 0.5) | Single-window AUC |
|---|---|---|---|---|
| Heart + breathing (6) | 0.74 | 33 / 43 | < 0.001 | 0.69 |
| EEG frequency + complexity (26) | 0.78 | 35 / 43 | < 0.001 | 0.70 |
| Both (32) | **0.84** | 38 / 43 | < 0.001 | 0.76 |

Wilcoxon signed-rank test over participants. Combined features: 0.86 with flow first, 0.81 with flow
second. Single-window AUC: how well the 12 single test windows are ranked, without averaging.
With 40 participants the scores were 0.73 / 0.77 / 0.83. The per-person models of those 40 are
unchanged; the increase comes from the three added participants, who all scored 1.0 with both
feature sets combined.

- **Compared with 60-s blocks** (`scripts/within_person.py`, the earlier analysis: one feature row per
  block, 35 features including LF/HF and pNN50): 0.71 / 0.73 / 0.76. The combined 10-s model is better
  in 18 participants, worse in 5 and equal in 20 (p = 0.008).
- **Other classifiers** (same windows, folds and features, fixed settings): an RBF-kernel SVM (0.83)
  and a random forest with 300 trees (0.83) were not better than logistic regression (p ≥ 0.24 for
  every feature set), so the simpler, interpretable model is kept.

**What drives the per-person models** (SHAP: `scripts/within_person_shap.py`; sign stability:
`scripts/within_person_sign_stability.py`; figures `reports/within_person_shap*_10s.png`,
`reports/within_person_sign_stability_10s.png`)

Per participant, the logistic regression is fitted on all 36 windows and explained with
`shap.LinearExplainer`. To see which directions are reliable, each model was also refitted on its 9
training sets; a feature's direction counted as stable in a person when all 9 refits agreed. Five
random-noise features were added as a reference: they were stable in at most 19 of 43 people.

- The most important features are mean heart rate, breathing-rate variability, breathing amplitude,
  and occipital Lempel-Ziv complexity and permutation entropy. Their direction differs between people:
  for example, higher heart rate pushes toward flow in 27 of 43 participants and toward frustration in
  the other 16. Heart rate and breathing amplitude have stable directions in 28 and 24 people, more than
  the noise features, and these stable directions still split between flow and frustration (17 vs 11
  and 15 vs 9). The strongest cues are person-specific.
- No feature points the same way in clearly more participants than expected by chance after
  correction for 32 features (FDR; smallest corrected p = 0.34). Uncorrected:
  - central theta pushes toward flow in 29 of 43 (p = 0.03);
  - occipital theta pushes toward flow in 27 of 43 (p = 0.13);
  - higher breathing-rate variability pushes toward frustration in 28 of 43 (p = 0.07).

  These features have low to medium importance.
- Among people with a stable sign (uncorrected; smallest FDR-corrected p = 0.31):
  - higher breathing-rate variability pushes toward frustration in 16 of 20 (p = 0.01);
  - central permutation entropy pushes toward frustration in 15 of 19 (p = 0.02);
  - central theta pushes toward flow in 14 of 20 (p = 0.12).

  Breathing-rate variability also stood out in the earlier 60-s models (20 of 24 toward frustration).
  Most features are stable in only slightly more people than the noise features (on average 20 vs 16
  of 43), so single weights of the per-person models remain only partly reliable.

### Calibrate-then-detect (production core)

`src/flowml/detector.py` turns the main within-person model into a per-person detector:
`calibrate()` fits it on a person's labelled 10-s windows (at least 2 minutes per state; missing
values are filled with calibration means), and `detect()` gives, for each new 10-s window, the flow
probability, a smoothed probability (mean of the last six windows, 60 s) and a label (flow if the
smoothed probability is above 0.5). `extract_features()` computes the 32 window features from a
person's cleaned EEG, ECG and breathing signals. Detectors are saved and versioned in the MLflow model
registry as `flow-detector-<person>`; loaded through MLflow's generic interface (`mlflow.pyfunc`),
a detector returns the probabilities of frustration and flow per window.

Demo (`scripts/calibrate_detect_demo.py`): each participant's detector is calibrated on the first two
minutes of flow and of frustration and applied to the unseen third minute of each. Detectors that the
demo registers are tagged `purpose = demo`.

| Held-out third minute (43 participants) | Result |
|---|---|
| Flow minute scored above frustration minute | 32 / 43 (0.74; p = 0.001) |
| Single-window AUC | 0.71 |
| Correct labels (smoothed, threshold 0.5) | 66% (flow 69%, frustration 63%; p = 0.003) |

Tests are one-sided against chance: an exact binomial test for the 32 of 43, and Wilcoxon signed-rank
tests for the label accuracy. The test minute has only six windows, so its labels are smoothed over the
windows seen so far (10 to 60 s); in continuous use, the smoothing window would already be full.

These scores are lower than in the main analysis (0.84), which tests every block of a segment; here
the detector only sees the first two minutes and must generalise forward in time to the last minute.
The calibration-quality check stored with each detector did not clearly predict how well a person's
detector did on the held-out minute: Spearman rho = 0.27 (p = 0.075) between calibration and held-out
window AUC, and rho = 0.19 (p = 0.22) between calibration and held-out paired accuracy. It should not
be read as a per-person guarantee.

A per-person label threshold was also tested on the first 40 participants and not kept. It was set from out-of-fold probabilities
on the calibration data (midpoint between the median smoothed probability of flow and of frustration).
Correct labels: 64.2% vs 64.4% with the fixed 0.5 (3 participants better, 6 worse, 31 equal; paired
Wilcoxon p = 0.81). The thresholds stayed close to 0.5 (0.42–0.62), so the label errors on the third
minute probably come from changes after calibration, which a threshold set on the calibration minutes
cannot capture.

**Input monitoring** (`src/flowml/monitoring.py`). `detect()` flags windows whose output should be read
with care; flags never change the probabilities or labels. Signal checks: heart rate outside 40–180 bpm
or missing, more than 20% of the window's beat intervals rejected, breathing rate outside 4–40 per
minute or missing, cleaned EEG above 400 µV on the feature channels, missing feature values. Range check:
a feature more than 5 SD from the person's calibration windows (mean and SD from the detector's own
standardisation, so older detectors are checked too). Output columns: `flagged`, `signal_flags`,
`out_of_range`, `n_out_of_range`; a calibration warning is added when calibration windows have signal
problems. The thresholds are conventions chosen to catch rare extremes, not validated cut-offs.

| On the study data (43 participants) | Windows flagged |
|---|---|
| Breathing rate above 40 per minute (all 1,548 windows) | 3.6% (up to 79/min, probably artefact) |
| Heart rate outside 40–180 bpm | none (42–122 bpm) |
| More than 20% of beats rejected | 0.1% (1 participant) |
| EEG above 400 µV | 0.3% (3 participants) |
| Range check, calibration windows (first two minutes) | 0% |
| Range check, held-out third minute | 5.6% (19 participants) |

The three added participants had no flagged windows; their cleaned EEG stayed below 75 µV.

In the demo setting, flagged windows were not classified worse (single window, p_flow > 0.5). Of 516
held-out windows, 46 were flagged:
- all flagged windows: 65% correct, vs 66% for unflagged windows;
- range flags: 72% vs 65% (Fisher p = 0.55);
- signal flags, mostly breathing rate: 53% vs 66% (p = 0.23).

So the flags mark unusual input, not wrong output.
Most breathing flags (35 of 56 windows) come from two participants (sub-03, sub-10) whose cleaned
breathing signal is several times weaker and less regular than typical, so their detected breaths and
breathing features are probably unreliable (checked by viewing their whole breathing signals with the
detected breaths).

### Command-line tool (`flowml`)

Installed with `pip install -e .` (`src/flowml/cli.py`; also `python -m flowml`). For a person with a
recording of EEG, ECG and breathing (RP), e.g. a 25-minute session, and known start and end times of a
flow and a frustration period (seconds from the start of the recording), one command runs the whole
workflow:

```
flowml run --raw P41/G_0041.vhdr --person sub-41 --flow 360 600 --frustration 840 1080 --crop-minutes 25 --out-dir results/sub-41
```

1. Cleans the EEG of the whole recording (as `preprocess` below).
2. Takes the first 240 s of each period and, as in the study, three 60-s blocks with 30-s gaps
   (0–60, 90–150, 180–240 s); 10-s window features inside the blocks. Periods shorter than 240 s or
   overlapping periods are rejected before the cleaning starts.
3. Calibrates on blocks 1 and 2 of each period (2 minutes per state), with the quality check.
4. Detects on block 3 of each period, which the detector has not seen, and reports whether the flow
   minute scored above the frustration minute, the window AUC and the share of correct labels. With
   one held-out minute per state this is a single comparison for one person, not a significance test.
5. Registers the tested detector in MLflow (`--no-register` skips this) and writes the cleaned EEG,
   `windows.csv` (all windows with state, block and role calibration / test), `detection.csv` and
   `summary.json` to `--out-dir`.

Only the two labelled periods are used. On participant 1 (about 1 min 45 s), the features equal the
study's window table (largest difference 8e-5, one EEG feature) and the held-out probabilities equal
the demo's (difference below 1e-5, same labels).

To try the tool without real data, `scripts/make_synthetic_recording.py` writes a synthetic recording in
the study's layout (`src/flowml/synthetic.py`; 31 EEG channels, ECG, RP, 25 min) with a known
difference in the flow period (default: heart rate +10 bpm, central 6-Hz theta +4 µV; `--hr-diff 0
--theta-uv 0` for none) and prints the matching `flowml run` command. This checks the software, not
whether flow can be detected; cleaning synthetic data took about 6 minutes.

The single steps can also be run separately, e.g. with other periods or other recordings:

```
flowml preprocess --raw P41/G_0041.vhdr --out sub-41_clean_raw.fif
flowml features   --eeg sub-41_clean_raw.fif --physio P41/G_0041.vhdr --start-s 360 --end-s 600 --state flow --out flow.csv
flowml features   --eeg sub-41_clean_raw.fif --physio P41/G_0041.vhdr --start-s 840 --end-s 1080 --state frustration --out frustration.csv
flowml calibrate  --person sub-41 --windows flow.csv frustration.csv
flowml detect     --person sub-41 --windows later.csv --out detected.csv
flowml info       --person sub-41
```

- `preprocess`: the study's EEG cleaning (`src/flowml/preprocess.py`: 1–40 Hz, 250 Hz, bad channels,
  ASR, ICA with ICLabel, interpolation, average reference) on one recording, about 1–2 minutes;
  `--crop-minutes 25` keeps the first 25 minutes as in the study. Expects the study's montage
  (standard 10-20 names, unrecorded reference Fz added back; `--online-reference none` if the reference
  is in the data). ICA is fitted on the whole recording, so this is for recorded sessions, not live use.
  ICLabel was designed for 1–100 Hz data and is applied here to 1–40 Hz data, as in the study.
  On participant 1 the result equals the study's cleaned file (largest difference 3e-6 µV).
- `features`: cleaned EEG (the `.fif` files of `preprocess_all.py`) and the raw recording with ECG and
  breathing channels → the 32 features per 10-s window, with the window start time and a 60-s block
  number (used by the calibration quality check).
- `calibrate`: at least 2 minutes per state; prints the quality check and warnings and registers the
  detector in MLflow (`--no-register` only checks).
- `detect`: flow probability, 60-s smoothed probability and label per window, in time order.
- Input problems (too little calibration data, a span outside the recording, unknown person) give a
  one-line message and exit code 2.

With the separate `features` command, blocks are consecutive 60-s chunks of the span, without the
study's 30-s gaps, so the quality check is likely somewhat optimistic; `run` uses the study's blocks.
Checked on participant 1 against the study tables: EEG and heart features are identical, breathing
features differ slightly (the study keeps the 30-s breathing context inside each 60-s block), and the
detector's probabilities on the held-out minute differ by at most 0.06 with the same labels.

### Web service

`src/flowml/service.py` (FastAPI) lets other programs use registered detectors: they send 10-s feature
windows (the 32 features, e.g. from `flowml features`) and get back the same results as `flowml detect`.

```
uvicorn flowml.service:app --port 8000
```

Then `http://127.0.0.1:8000/docs` shows every endpoint with a form to try it in the browser.

| Endpoint | Does |
|---|---|
| `GET /health` | service running; which registry it uses |
| `GET /detectors/{person}` | registered versions with calibration information (as `flowml info`) |
| `POST /detectors/{person}/detect` | windows → `p_flow`, `p_flow_smooth`, `label` and monitoring flags per window; `?version=` picks a version (default latest) |
| `POST /detectors/{person}/calibrate` | labelled windows (`state`, optional `block`) → new registered detector (tag `source = service`), quality check, warnings |

Request body: `{"windows": [{"t_start_s": 600, "hr_mean": 74.1, ..., "eeg_max_abs_uv": 52.0}, ...]}`.
- `p_flow_smooth` (mean of the last six windows) uses only the windows of one request; send the last six
  windows for a 60-s smoothed value.
- Detectors come from the MLflow registry in the folder `FLOWML_REGISTRY` (default: the project
  folder); a detector is loaded once and kept in memory (first request about 3 s, then about 20 ms).
- Input problems give a clear message: unknown person or version (404), missing or non-numeric
  features, too few calibration windows, more than 10,000 windows (422). Missing values come back as
  `null`.
- Local use only: uvicorn listens on 127.0.0.1 by default and there is no login.

`flowml to-json` turns a window table into such a request body, e.g. to paste into the `/docs` form:

```
flowml to-json --windows results/sub-41/windows.csv --for calibrate --role calibration --out calibrate.json
flowml to-json --windows results/sub-41/windows.csv --for detect --role test --state flow --out detect_flow.json
```

`--for calibrate` keeps `state` (and `block`); `--for detect` leaves out `state`, `block` and `role`, so
the request carries no answers. `--role` (calibration / test, the column written by `flowml run`) and
`--state` select windows. The 32 features, `t_start_s` and the two signal-quality columns are kept.

Checked on participant 1's held-out minute: the service's probabilities equal the demo's (difference
below 1e-15) with the same labels; the same holds for `flowml run`'s `windows.csv` sent through
`flowml to-json` (difference at most 2e-6).

### Docker image (web service)

The `Dockerfile` packages the web service with Python 3.11 and only the packages it needs
(`requirements-service.txt`, exact versions from `requirements-lock.txt`; no PyTorch). The image contains
no data and no detectors (`.dockerignore` admits only `src/`, `configs/` and the package lists); the
registry folder (`mlflow.db` + `mlruns/`) is mounted at `/registry`:

```
docker build -t flowml-service .
docker run --rm -p 127.0.0.1:8000:8000 -v D:\EUProjectIGPP\flow-eeg-ml:/registry flowml-service
```

Then `http://127.0.0.1:8000/docs` as above. `-p 127.0.0.1:8000:8000` keeps the service reachable from
this computer only; detectors calibrated through the container are saved in the mounted folder.
MLflow stores the absolute path of each model's files; when that path does not exist (a registry
moved, or mounted into the container), `load_detector` finds the same files under the registry
folder's `mlruns/`.

The image is built and checked by CI after every push (job `docker`: `/health` from outside, then
`scripts/check_service.py` inside the container calibrates and detects on synthetic windows). It has
also been run on a local Docker installation. It is not published to an image registry.

### 4. Group-level physiology (each participant's flow vs frustration average)

| Measure | Participants | Sign test |
|---|---|---|
| HF heart-rate variability lower in flow | 32 / 43 | p = 0.002 |
| Breathing-rate variability lower in flow | 32 / 43 | p = 0.002 |
| Occipital theta power higher in flow | 33 / 43 | p = 0.0006 |

All three point the same way whether flow came before or after frustration. For example, HF is lower
in flow in 20 of 27 people with flow first and in 12 of 16 with flow second. HF was computed on
2-minute windows; on fixed 120-s windows the count is 28/43 (p = 0.066). With 40 participants the
counts were 30/40, 29/40 and 31/40. Lower HF variability in flow is consistent with reduced parasympathetic activity
reported in Khoshnoud et al. (2022).

## Limitations

- **Time in session.** Boredom is always first (and therefore excluded), and flow precedes frustration
  in 27 of 43 participants.
  Many signals drift over a session (theta falls, alpha rises), so time can mimic state effects. Results
  above are reported with time and order controls.
- **One segment per state.** Each state is a single continuous 4-minute recording, so any two
  segments of the same session may differ for reasons other than the state (slow drifts, electrode
  or posture changes). The within-person result shows that the flow and frustration segments can be
  told apart; it does not show that the separating features are specific to flow. Confirming a
  flow-specific marker needs repeated flow and frustration periods per participant, ideally across
  sessions. The same applies to the per-person explanations: the person-specific feature directions
  may reflect differences between the two recording periods rather than individual expressions of flow. 
  An exploratory check on heart rate supports this: the direction of each person's heart-rate weight was unrelated to condition order (Fisher p = 1.0), but within-state drift (median largest drift 2.6 bpm) was about as large as the flow–frustration difference (median 2.2 bpm), so per-person differences cannot be clearly separated from variation within a recording period.
- **Condition-specific microstate maps.** A cross-fit of every condition's maps to every condition's
  EEG showed that the microstate parameters depend mainly on which map set is fitted (mean partial
  η² 0.56) rather than on which condition the EEG comes from (0.035). Differences between conditions found
  with per-condition maps, as in the paper's replication, therefore partly reflect the maps
  themselves.
- **Sample size.** With 43 participants, effects around 60% accuracy cannot be confirmed; the direction
  results of the per-person models do not survive correction (FDR) for multiple features. The
  across-participant scores changed noticeably when three participants were added (see section 2).
- **Three participants from EEGLAB exports.** Participants 36, 43 and 44 start from 250-Hz exports
  instead of the 1000-Hz BrainVision recordings. On five participants with both formats, this route
  gave nearly the same features and identical within-person results (see Data), but small
  differences, such as one ICA component more or less, are possible.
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

For the exact package versions used here (torch as the CPU build), install the lock file instead of
`requirements.txt`:

```
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

GitHub Actions (`.github/workflows/tests.yml`) installs these versions on Linux (Python 3.11) and runs
all tests after every push to `main`; the badge at the top shows the result.

Run in this order (each script's docstring lists its outputs):

| Step | Script |
|---|---|
| Combine EEGLAB EEG with ECG + breathing (participants 36, 43, 44; once) | `python scripts/convert_eeglab_recordings.py` |
| Clean EEG | `python scripts/preprocess_all.py` |
| Microstate maps (individual and reference) | `python scripts/microstate_maps.py` |
| Paper replication | `python scripts/replicate_with_paper_maps.py`, `python scripts/crossfit_check.py` |
| Microstate features | `python scripts/microstate_features.py` |
| Heart + breathing features | `python scripts/physio_features.py`, `python scripts/physio_features.py --window-s 120` |
| EEG frequency + complexity | `python scripts/eeg_spectral_features.py` |
| Flow vs frustration, new people | `python scripts/flow_vs_frustration.py`, `python scripts/flow_vs_frustration_120s.py` |
| EEGNet, new people | `python scripts/flow_vs_frustration_eegnet.py`, `python scripts/plot_eegnet_history.py` |
| Flow vs frustration, within people (main: 10-s windows) | `python scripts/within_person_10s.py`, `python scripts/within_person_shap.py`, `python scripts/within_person_sign_stability.py` |
| Within people, earlier 60-s analysis | `python scripts/within_person.py`, `python scripts/within_person_shap.py --blocks-60s`, `python scripts/within_person_sign_stability.py --blocks-60s` |
| Calibrate-then-detect demo (registers 10 detectors in MLflow) | `python scripts/calibrate_detect_demo.py` |

### Experiment tracking (MLflow)

`within_person_10s.py`, `within_person.py` and `flow_vs_frustration_eegnet.py` record every run with MLflow
(`src/flowml/tracking.py`): settings, the full config file, script name and git commit (with a flag
for uncommitted changes), results, output tables, and for EEGNet the training and validation loss per
epoch of every fold plus the trained networks. Runs are stored locally in `mlflow.db` and `mlruns/`
(both git-ignored); add `--no-mlflow` to run a script without recording. To browse the runs, in the
project folder:

```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

then open http://127.0.0.1:5000, switch to **Model training** (top left), and choose an experiment
(`within-person-10s`, `within-person`, `eegnet-new-people`, `flow-detector`, `flow-detector-demo`);
registered detectors are under **Models**.

## Reference

Khoshnoud, S., Alvarez Igarzábal, F., & Wittmann, M. (2026). *Brain Topography*, 39, 93.
