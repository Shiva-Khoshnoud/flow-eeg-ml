# flow-eeg-ml: notes for Claude Code

Detecting flow vs frustration from EEG, heart (ECG) and breathing (RP) signals recorded while
43 people played *Thumper* (Khoshnoud, Alvarez Igarzábal & Wittmann, 2026, *Brain Topography* 39:93).
A portfolio project: a confound-aware analysis plus a production-style, per-person flow detector.
README.md has the full methods and results; MODEL_CARD.md the intended use and limitations.

## Setup
- Windows, VS Code, Python 3.11 virtual environment `.venv` (CPU only; the GPU is too old for PyTorch).
- `pip install -r requirements.txt`, `pip install -e .`, then `pytest` (74 tests should pass).
- All settings: `configs/default.yaml`. Library code: `src/flowml/`. One script per step: `scripts/`.
- Data live in `data/raw/` and `data/processed/` and are never committed (git-ignored).
- CI (2026-11-05): `.github/workflows/tests.yml` runs `pytest` on ubuntu, Python 3.11, after each push / PR
  to main, installing `requirements-lock.txt` (pip freeze of `.venv` without flowml and pywin32; torch
  pinned as `+cpu`, needs `--extra-index-url https://download.pytorch.org/whl/cpu`). After adding or
  upgrading a package, regenerate the lock file the same way. Tests must not need files from `data/`.
  Runner pinned to ubuntu-24.04 (ubuntu-latest moves to 26.04; upgrade deliberately); checkout@v5,
  setup-python@v6 (Node 24). Second job `docker` (2026-11-15): builds the image, `/health` from outside, then `scripts/check_service.py`
  inside the container (calibrate + detect on synthetic windows, the container's own empty registry).

## Data
- Three 4-min segments per person (boredom, flow, frustration) from `data/raw/IntervalOnsets.xlsx`.
- 43 participants analysed; 8 and 24 excluded as in the paper.
- 36, 43, 44 added (2026-11-26) from EEGLAB exports.
  - Sources: EEG `.set` at 250 Hz, in µV; ECG and RP `.mat` from `D:\EUProjectIGPP\FlowcorrelatesStudy`.
    RP in the `.mat` is in mV (BrainVision / 1000).
  - `scripts/convert_eeglab_recordings.py` writes `data/raw/P{id}/G_{id}_2_combined_raw.fif`
    (via `src/flowml/eeglab_io.py`).
  - `preprocess.find_recording` takes `*.vhdr`, otherwise `*_combined_raw.fif` (alias `find_vhdr` kept).
  - `--validate` converts sub-01..05. The local `scripts/check_eeglab_conversion.py` compares them:
    features r_within ≥ 0.98, identical paired accuracies.
  - Old 40-person results backed up in `data/processed/_before_n43/`.
- Boredom is always the first segment, so it is excluded: every classification is flow vs frustration.
  Flow came before frustration in 27 of 43 people, so results are always reported by condition order.

## Run order
| Step | Script |
|---|---|
| EEGLAB participants (once) | `scripts/convert_eeglab_recordings.py` |
| Clean EEG | `scripts/preprocess_all.py` (one recording: `flowml preprocess`) |
| Microstate maps | `scripts/microstate_maps.py` |
| Paper replication | `scripts/replicate_with_paper_maps.py`, `scripts/crossfit_check.py` |
| Microstate features | `scripts/microstate_features.py` |
| Heart + breathing features | `scripts/physio_features.py` (and `--window-s 120`) |
| EEG frequency + complexity | `scripts/eeg_spectral_features.py` |
| New people (across participants) | `scripts/flow_vs_frustration.py`, `scripts/flow_vs_frustration_120s.py` |
| EEGNet (about 80 min) | `scripts/flow_vs_frustration_eegnet.py`, `scripts/plot_eegnet_history.py` |
| Within people, main (10-s windows) | `scripts/within_person_10s.py`, `scripts/within_person_shap.py`, `scripts/within_person_sign_stability.py` |
| Within people, earlier 60-s analysis | `scripts/within_person.py` and the two scripts above with `--blocks-60s` |
| Calibrate-then-detect demo | `scripts/calibrate_detect_demo.py` (registers 10 detectors in MLflow) |
| Command-line tool | `flowml run` (whole workflow); single steps `preprocess / features / calibrate / detect / info`, `to-json` (window table -> service request) (`src/flowml/cli.py`, see README) |
| Web service | `uvicorn flowml.service:app --port 8000`, then http://127.0.0.1:8000/docs (`src/flowml/service.py`) |
| Synthetic test recording | `scripts/make_synthetic_recording.py` (`src/flowml/synthetic.py`; built-in flow difference, `--hr-diff 0 --theta-uv 0` = none) |

`--reuse` reuses saved features (fast); without it, features are rebuilt from the recordings.

## Main results (n = 43, rerun 2026-11-26; the README is the reference)
- Replication: all 15 significant effects of the paper's Table 1 reproduced; 4 effects not significant
  in the paper are significant here (B GEV, A and D duration, D occurrence).
- New people: after correction for 7 feature sets, no permutation-tested model beats chance once time
  in session and order are controlled for (best order-balanced paired accuracy 0.68, heart + breathing
  + EEG frequency + complexity, p = 0.045 uncorrected, BH p = 0.31).
  - Permutation fix (2026-11-27, `flow_vs_frustration_120s.py`): a swapped participant's order group
    flips with the labels; p-values slightly lower than before (best model 0.055 -> 0.045).
  - EEGNet 0.68, sign test 29/43, p = 0.032. This is one run, barely trained (best epoch 1-2, chunk
    balanced accuracy 0.51), with no permutation test, so it is reported as not robust.
  - Across-person scores are unstable: EEG frequency + complexity went from 0.67 (n = 40) to 0.54.
- Within people (main): 10-s windows, logistic regression (C = 0.1), 32 features
  (6 heart + breathing, 26 EEG without temporal sites).
  - Paired accuracy 0.74 / 0.78 / 0.84 for heart + breathing / EEG / both (38 of 43 above chance).
  - 60-s blocks gave 0.76 (10-s better, p = 0.008).
  - SVM and random forest were not better than logistic regression.
- Explanations: the strongest cues (heart rate, breathing, EEG complexity) differ in direction between
  people; weak shared tendencies (steadier breathing, higher central theta in flow) do not survive FDR.
- Detector demo (calibrate on 2 min per state, detect on the unseen third minute): 32 of 43 correct,
  window AUC 0.71, correct labels 66%. The stored calibration-quality check did not clearly predict
  held-out performance (window AUC: rho = 0.27, p = 0.075; paired accuracy: rho = 0.19, p = 0.22).

## Design rules (keep these)
- No leakage: nothing from a test participant or test block is used to fit anything (maps, scalers, models).
- Paired accuracy is the main within-person metric; thresholded block accuracy is biased with few blocks.
- Within-person design: three 60-s blocks per segment with 30-s gaps; train on 2 + 2 blocks, test on
  1 + 1 (9 folds); 10-s windows inside the blocks.
- Temporal EEG electrodes are excluded from the main analyses (muscle activity).
- The control-period (unlabelled gameplay) analysis was removed; it is mentioned only as a limitation.
- Microstate maps are named A–F by matching them to the paper's Cartool maps (`templates/cartool_ep`).
- The group-level physiology numbers in the README have no script (deliberate decision).
- Main limitation: one continuous segment per state, so within-person separation may partly reflect
  recording periods rather than the states.

## MLflow
- `src/flowml/tracking.py` (`track_run`); runs stored in `mlflow.db` and `mlruns/` (git-ignored).
- Tracked: `within_person_10s.py`, `within_person.py`, `flow_vs_frustration_eegnet.py`,
  `calibrate_detect_demo.py`; `--no-mlflow` switches recording off.
- Viewer: `mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1` in the project folder, then
  http://127.0.0.1:5000 and select **Model training** (top left); detectors are under **Models**.

## Detector (`src/flowml/detector.py`)
- `extract_features` (signals -> 32 features per 10-s window), `calibrate` (at least 12 windows = 2 min per
  state), `detect` (p_flow, 60-s smoothed p_flow, label at 0.5), `save_detector` / `load_detector`
  (MLflow model registry, `flow-detector-<person>`; skops format with trusted type `numpy.dtype`).
  `load_detector` also restores window counts, quality check and warnings from the registering run.
  Through `mlflow.pyfunc` a detector returns predict_proba (p frustration, p flow). `save_detector(tags=)`
  tags run and model version; the demo registers after scoring everyone, tagged `purpose=demo` + `demo_id`.
- Decided (2026-11-03): the label stays at a fixed 0.5. A per-person threshold (midpoint of out-of-fold
  smoothed medians on the calibration data) was tested and removed: 64.2% vs 64.4% correct labels,
  p = 0.81 (README, detector section).
- CLI `preprocess` (2026-11-03): raw recording -> cleaned EEG via `preprocess.preprocess_recording`
  (shared with `preprocess_subject` / `preprocess_all.py`); `--crop-minutes` (study: 25),
  `--online-reference` (default Fz), `--qc`. sub-01 output equals the study file (max diff 3e-6 µV).
  Four known MNE notices are filtered in the CLI (montage 'standard_1020' is deprecated, removed in
  MNE 1.14 -> config needs a change before upgrading MNE; ICLabel 1-100 Hz note).
- Monitoring (2026-11-06, `src/flowml/monitoring.py`): flags only, never changes p_flow / labels.
  HR 40-180 bpm, >20% beats rejected (`ecg_rejected_pct`), breathing 4-40/min, EEG > 400 µV on feature
  channels (`eeg_max_abs_uv`; user chose 400, preprocessing is rigorous), missing values, |z| > 5 vs the
  detector's own StandardScaler. Columns from `extract_features` / `physio_window_rows` (not features).
  Study data (n = 43): flagged held-out windows not less accurate (65% vs 66%) -> README says flags mark unusual
  input, not wrong output. Breathing limit stays 40/min (user, 2026-11-15): most >40 flags are sub-03 and
  sub-10 (weak, irregular belt signal).
- Not every script goes into git: personal check scripts (e.g. `scripts/inspect_breathing.py`) stay local,
  listed in `.git/info/exclude`. Ask the user before adding a new script to a commit.
- CLI `run` (2026-11-03, the main use): raw recording + `--flow START END` + `--frustration START END`
  (>= 240 s each, first 240 s used) -> clean whole recording -> study blocks 0-60/90-150/180-240 s
  (`extract_features(blocks=)`, 30-s context inside the block) -> calibrate on blocks 1-2, detect on
  held-out block 3 (as the demo) -> registers the tested model; writes clean fif, windows.csv,
  detection.csv, summary.json. sub-01: features equal the study table, p_flow equals the demo (<1e-5).
  Only the labelled periods are used; no whole-session detection (user's decision, not to be reported).
- CLI (`src/flowml/cli.py`, entry point in `pyproject.toml`): `features` (cleaned EEG .fif + raw .vhdr,
  span in recording seconds -> window table with `t_start_s`, `block` = 60-s chunk, `state`), `calibrate`
  (registers, tag `source=cli`; `--no-register`), `detect`, `info`; `--root` = registry folder.
  Input problems -> one line + exit code 2. Contiguous blocks (no 30-s gaps) make the quality check
  somewhat optimistic. Checked on sub-01 vs study tables: EEG/heart identical, breathing slightly
  different, held-out p_flow within 0.06, same labels.

## Web service (`src/flowml/service.py`, 2026-11-15)
- FastAPI: `/health`, `/detectors/{person}`, `/detectors/{person}/detect` (`?version=`),
  `/detectors/{person}/calibrate` (tag `source=service`). Feature windows only (no recordings); `flowml to-json` makes the request body
  from a window table (`--for calibrate` keeps state/block, `--for detect` drops state/block/role; `--role`, `--state`).
- User-approved choices: smoothing per request only; local only (127.0.0.1, no login); registry folder
  `FLOWML_REGISTRY` (default project); detectors cached by (registry, person, version number).
- Shared with the CLI: `detector.detector_versions` (flowml info), `detector.resolve_version`,
  `load_detector` sets `det.version`. Person id must match `[A-Za-z0-9_-]{1,64}`; max 10,000 windows.
- Test client needs `httpx2` (Starlette 1.10 deprecates `httpx`); in requirements and the lock file.
- Main `mlflow.db` holds the demo runs + 10 demo detectors (sub-01 ... sub-11, `purpose=demo`):
  version 1 from 2026-11-15 (n = 40) and version 2 from the n = 43 rerun on 2026-11-26.
- `flowml run` tests went to `data/processed/cli_test/` (separate registry).

## Docker (2026-11-15)
- `Dockerfile` (python:3.11-slim, non-root user `flowml`, port 8000, `FLOWML_REGISTRY=/registry`, HEALTHCHECK),
  `requirements-service.txt` installed with `-c requirements-lock.txt` (no torch; antropy, fooof, neurokit2
  and mne are needed because `detector.py` imports the feature code at import time), `.dockerignore`
  admits only src/, configs/, pyproject.toml and the package lists. Not published to any image registry.
- MLflow stores absolute artifact paths (`file:///D:/...`); `detector._model_files` falls back to
  `<root>/mlruns/...` when that path does not exist (moved registry or Docker mount), so the demo
  detectors load in the container. Test: `test_registry_still_loads_after_moving_the_folder`.
- `scripts/check_service.py` checks a running service (registers `service-check`: use a test registry).

## Next steps
1. Done: CI, input monitoring, FastAPI service, Docker image (checked in CI and also run on a local
   Docker installation).
2. Done (2026-11-26): participants 36, 43 and 44 added from their EEGLAB files; everything rerun.
