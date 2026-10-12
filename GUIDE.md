# flow-eeg-ml: Step-by-step guide

*Status as of 9 October 2026. Project folder on the PC: `D:\EUProjectIGPP\flow-eeg-ml` (Python 3.11 venv).*

**Goal:** predict flow / boredom / frustration from an EEG segment of a person the model has never seen, validated across participants and served like a production system. Built on Khoshnoud, Alvarez Igarzábal & Wittmann (2026), *Brain Topography* 39:93.

---

## Part 1: Foundations ✅

### Step 1: Project skeleton ✅
- Folders `configs/`, `data/raw`, `data/processed`, `src/flowml`, `tests`, `scripts`, `templates`; Git repository; venv.
- Run: `cd /d D:\EUProjectIGPP\flow-eeg-ml` → `.venv\Scripts\activate` → `pip install -r requirements.txt` → `pytest` (31 tests pass).

### Step 2: Configuration ✅
- All settings live in `configs/default.yaml` (data, preprocessing, microstates, CV, deep learning).

### Step 3: Evaluation metric ✅
- Balanced accuracy computed **per held-out participant**, then averaged, always shown next to chance (`src/flowml/evaluate.py`).

### Step 4: Segment table ✅
- `data/raw/IntervalOnsets.xlsx` → one row per segment (`src/flowml/segments.py`).
- 43 participants (8 and 24 excluded as in the paper). Raw EEG is currently available for 40 of them; 36, 43 and 44 exist as EEGLAB `.set` files, to be added later.
- **Confound:** boredom is always the first segment.

---

## Part 2: Data ✅

### Step 5: Preprocessing (automatic Python pipeline) ✅
`scripts/preprocess_all.py` → `data/processed/sub-XX_clean_raw.fif` + `preprocess_qc.csv`

| Setting | Value |
|---|---|
| Reference | Fz (online), added back → average reference |
| Filter / sampling | 1–40 Hz, 250 Hz |
| Bad channels | flat, 20–40 Hz noise (robust z > 8), or max correlation < 0.4 → interpolated |
| ASR | cutoff 20 |
| ICA | extended Infomax (Picard) + ICLabel; remove eye / muscle / heart / line / channel noise with p ≥ 0.8 |
| Result | 40/40 OK; 0–3 bad channels (mean 0.5); 2–9 ICs removed |

Differences from the paper: Infomax instead of AMICA; no dipole-based IC rejection.

### Step 6: Paper's cleaned data ✅
- 129 Cartool input files (`data/raw/cartool_bdf/G0xx2BD|FL|FR.bdf`): 43 subjects, 230 s, 32 ch, average reference.
- The last second of subject 1 and subject 2 frustration is corrupted and cut at the marker.

---

## Part 3: Baseline ✅

### Step 7: Time-only baseline ✅
`scripts/time_baseline.py`: predicts the state from timing alone, no EEG.

| Task | Order in session | Chance |
|---|---|---|
| 3-class | **0.75** | 0.33 |
| Flow vs. frustration | **0.63** | 0.50 |

**Any EEG model has to beat these numbers, not just chance.**

---

## Part 4: Microstates and replication of the paper ✅

### Step 8: Microstate method matched to Cartool ✅
Settings taken from your Cartool `.vrb` logs:
- Spatial filter "Interseptile Weighted Mean"
- 1–40 Hz
- GFP peaks → modified k-means, k = 6, polarity ignored
- Individual → per-condition group → combined maps
- Back-fitting: |r| < 0.5 = unlabelled; segments ≤ 4 frames rejected; no smoothing
- Parameters: GEV, mean duration, time coverage, occurrence

### Step 9: Replication with the paper's data and maps ✅
`scripts/replicate_with_paper_maps.py` fits the paper's `.ep` maps to the paper's `.bdf` files.
- **20 of 24 significance results agree with Table 1.**
- The flow effects reproduce: **E lower; B and F higher; C lower.**
- Unlabelled time 1.8% (paper 1.5%); GEV 65% (paper 65–70%).
- Durations and occurrence are on a different scale from Cartool (about 0.7× and 1.8×) but follow the same pattern.
- Mapping from the boredom `.ep` file rows to the paper's letters: 6 = A, 3 = B, 1 = C, 2 = D, 4 = E, 5 = F.

### Step 10: Cross-fit check ✅
Every condition's maps were fitted to every condition's EEG.
- **The parameters follow the map set used** (partial η² ≈ 0.5), not which condition's EEG it is (η² ≈ 0.03).
- With one common map set for all conditions: no condition effects.
- Interpretation (Shiva): each state has its own map configuration, which reflects different network engagement.

---

## Part 5: Machine learning, in progress

### Step 11: Microstate classification ✅
`scripts/microstate_features.py` + `scripts/microstate_classify.py`
- 30-s chunks; maps rebuilt in each fold from **training participants only**.
- Features: 24 shared-map features + 3 "which condition's maps fit best" features.
- 5-fold GroupKFold by participant; logistic regression (C tuned in inner CV) and random forest; chunk probabilities averaged per segment.

| Inputs (your `.bdf` data, 43 subjects) | 3-class | Flow vs. frustration |
|---|---|---|
| Time only | **0.75** | **0.63** |
| Shared maps | 0.34–0.35 | 0.49–0.52 |
| Condition-map fit | 0.33–0.37 | 0.45–0.54 |
| Fit, normalised within each person | 0.43 (p = .06) | 0.62 (p = .09) |

**Conclusion:** microstate features do not generalise across people beyond chance or the time baseline. The Python-cleaned data give the same picture. The best variant is exploratory: it was the best of 12 combinations and is not significant.

### Step 12: EEGNet on the raw EEG ⏭ next
- 4-s windows, 32 channels, 128 Hz; same folds; with and without per-person normalisation.
- Needs PyTorch on the PC (check for a GPU with `nvidia-smi`).

### Step 13: Sanity and confound checks
- Shuffled labels → should give chance
- Planted effect in synthetic data → should be found
- Time-in-session model
- Muscle (20–40 Hz temporal) model

### Step 14: Experiment tracking
- MLflow: parameters, metrics and models for every run.

---

## Part 6: Production

| Step | What |
|---|---|
| 15 | Command-line entry points (`flowml preprocess / features / train / evaluate`) |
| 16 | FastAPI service: upload EEG → state per 30-s chunk |
| 17 | Docker container |
| 18 | Input monitoring (channel count, sampling rate, amplitude, drift) |
| 19 | GitHub Actions CI: tests on every push |
| 20 | Full-session timeline demo for held-out participants (descriptive only) |
| 21 | README + model card with honest performance, including the time baseline |

---

## Open items
- Add subjects 36, 43, 44 from their EEGLAB `.set` files to the Python pipeline.
- Optional: the stricter ICA rule from the paper (dipole residual variance).
- Data governance: confirm with IGPP that consent and ethics (IGPP-2019-01) cover the secondary ML analysis; raw data never goes to GitHub.
- Honest caveat for all results: segments were chosen as the clearest examples of each state, so real-world accuracy would likely be lower.
