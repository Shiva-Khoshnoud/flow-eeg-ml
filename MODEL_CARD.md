# Model card: flow vs frustration (flow-eeg-ml)

## Model details

- **Main model:** a per-person classifier separating flow from frustration. Standardisation followed
  by logistic regression (L2, C = 0.1), trained on 60-s blocks of one participant's own data
  (`src/flowml/within_person.py`).
- **Inputs:** 35 features per 60-s block: 9 heart and breathing features and 26 EEG frequency and
  complexity features (temporal electrodes excluded).
- **Other models evaluated (research only):** logistic regression and random forest on microstate,
  physiological and spectral features across participants; EEGNet on raw EEG. None generalised to new
  participants (see README).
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
  60-s blocks with 30-s gaps.
- Within-person evaluation: train on 2 + 2 blocks, test on the held-out 1 + 1, all 9 combinations.

## Metrics

Paired accuracy: the share of test pairs in which the flow block receives the higher flow probability
(chance 50%). Thresholded block accuracy is not used as the main metric because, with 4 training
blocks, it is biased below chance for any data.

| Features | Paired accuracy (mean of 40 participants) |
|---|---|
| Heart + breathing | 0.71 |
| EEG frequency + complexity | 0.71 |
| Combined | 0.75 |

Across participants (no calibration), no feature set exceeded chance once time in session and
condition order were controlled for (best order-balanced paired accuracy 0.67, p = 0.065).

## Explanations

SHAP values of the per-person models, with a sign-stability check (each model refitted on the 9
cross-validation training sets; random-noise features as reference). The most important features
(breathing amplitude, heart rate, RMSSD) have stable but person-specific directions. Only higher
breathing-rate variability points toward frustration in most participants with a stable sign (18 of
22); posterior theta tends toward flow but is unstable in most people. No direction result survives
correction for 35 features.

## Limitations and risks

- One continuous segment per state: part of the separability may reflect differences between recording
  periods rather than the states; the model has not been tested on repeated flow and frustration
  periods.
- Condition order was not fully counterbalanced (boredom first; flow before frustration in 25 of 40),
  so slow drifts over the session can mimic state effects.
- 40 participants, one session each, segments chosen as clear examples of each state.
- Frontal EEG features can carry eye and muscle activity.

## Data protection

Raw and processed data are not part of the repository. The models and features are derived from
personal physiological data collected under ethics approval IGPP-2019-01; public sharing of derived
results has been confirmed. Per-participant data and trained per-person models are not published.
