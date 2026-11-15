# Model card: flow vs frustration (flow-eeg-ml)

## Model details

- **Main model:** a per-person classifier separating flow from frustration. Standardisation followed
  by logistic regression (L2, C = 0.1), trained on 10-s windows of one participant's own data
  (`src/flowml/within_person.py`, `scripts/within_person_10s.py`).
- **Inputs:** 32 features per 10-s window: 6 heart and breathing features (mean and SD of heart rate,
  RMSSD, breathing rate and amplitude, breathing-rate variability over the surrounding 30 s) and 26 EEG
  frequency and complexity features (temporal electrodes excluded).
- **Other models evaluated (research only):** logistic regression and random forest on microstate,
  physiological and spectral features across participants; EEGNet on raw EEG. None generalised to new
  participants (see README). Within people, an RBF-kernel SVM and a random forest were not better than
  logistic regression; a 60-s block version of the main model reached 0.75.
- **Developer:** Shiva Khoshnoud. Version 0.1.0, October 2026.

## Intended use

- Research on physiological and EEG correlates of flow during gameplay.
- Demonstrating a leakage-safe, confound-aware evaluation pipeline for state classification from
  biosignals.

**Not intended for:** clinical or diagnostic use, decisions about individuals, or real-time flow
detection in products. The model has not been validated across sessions or on independent data.

## Training and evaluation data

- 40 adult participants playing *Thumper* for 25 minutes (Khoshnoud, Alvarez Igarzábal & Wittmann,
  2026). 32-channel EEG, ECG and respiration.
- One 4-minute flow segment and one 4-minute frustration segment per participant, each split into three
  60-s blocks with 30-s gaps, and each block into six 10-s windows.
- Within-person evaluation: train on the windows of 2 + 2 blocks (24 windows), test on the windows of
  the held-out 1 + 1 blocks, all 9 combinations.

## Metrics

Paired accuracy: the share of test pairs in which the flow block (mean flow probability of its six
10-s windows) scores higher than the frustration block (chance 50%). Single-window AUC: how well single
10-s test windows are ranked.

| Features | Paired accuracy (mean of 40 participants) | Single-window AUC |
|---|---|---|
| Heart + breathing | 0.73 | 0.69 |
| EEG frequency + complexity | 0.77 | 0.69 |
| Combined | 0.83 (35 of 40 above chance) | 0.75 |

Across participants (no calibration), no feature set exceeded chance once time in session and
condition order were controlled for (best order-balanced paired accuracy 0.67, p = 0.065).

## Explanations

SHAP values of the per-person 10-s models: the most important features (heart rate, breathing-rate
variability, breathing amplitude, occipital EEG complexity) point in different directions in different
people. No feature has a direction shared by clearly more participants than chance after correction for
32 features. A sign-stability check (each model refitted on its 9 training sets, random-noise features
as reference) shows that the strongest cues have stable but person-specific directions; only higher
breathing-rate variability leans toward frustration in most people with a stable sign (14 of 18,
uncorrected).

## Limitations and risks

- One continuous segment per state: part of the separability may reflect differences between recording
  periods rather than the states; the model has not been tested on repeated flow and frustration
  periods.
- Condition order was not fully counterbalanced (boredom first; flow before frustration in 25 of 40),
  so slow drifts over the session can mimic state effects.
- 40 participants, one session each, segments chosen as clear examples of each state.
- Frontal EEG features can carry eye and muscle activity.
- Input monitoring flags implausible signals and windows far outside the calibration data, but the
  flags did not identify less accurate windows on the study data (README, detector section); an
  unflagged output is not a guarantee.

## Data protection

Raw and processed data are not part of the repository. The models and features are derived from
personal physiological data collected under ethics approval IGPP-2019-01; public sharing of derived
results has been confirmed. Per-participant data and trained per-person models are not published.
