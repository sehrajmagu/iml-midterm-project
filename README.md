# Sehraj Magu — IML Midterm Project, Track B

> Individual submission for CS-3410 / MAT-3211-1, Ashoka University.
> The dataset is **simulated**; see the track's Kaggle page.

| Field | Value |
|---|---|
| Student | Sehraj Magu, 1020241206 |
| Kaggle username | sehrajmagu |
| Track | B: Behavioural Economics |
| Team (leaderboard only) | make_no_mistakes |
| Research question | Do theory-motivated features (EV gap, final wealth, probability of the larger outcome, domain x frame interaction) improve a regularised logistic regression's ranking of risky choices for unseen participants? |

## 1. Environment
- Python 3.9.6; operating system macOS 26.6.2 (arm64).
- Install: `python3 -m pip install -r requirements.txt` (every version pinned, including transitive dependencies).
- Hardware used and approximate runtime: MacBook Air, Apple M5 (10 cores), 16 GB RAM, CPU only; the full
  rebuild takes about 67 seconds.

## 2. Data
Download `train.csv`, `test.csv` and `sample_submission.csv` from
<https://www.kaggle.com/datasets/samarjeetsinghmalik/iml2026-track-b-simulated-risky-choice> into `data/`.
Do not commit the data if the course asks you not to.

## 3. Reproduce everything
```bash
python3 run_all.py --seed 0
```
This regenerates every table and figure in the report, `experimental_results.csv` and
`predictions/submission.csv`. It runs the five baselines, the five experiments, the final model and
the error analysis in order, and also writes `figures/` and `results/error_analysis/`.

## 4. Map from report to code
| Report item | Produced by |
|---|---|
| Table 1 | `experimental_results.csv`, written by `src/baselines.py` (runs B01–B05) and `src/experiments.py` (runs B06–B14) |
| Figure 1 | `figures/calibration.png` and `figures/auc_by_domain.png`, from `src/error_analysis.py` (`plot_calibration`, `plot_auc_by_domain`) |
| Prediction file | `predictions/submission.csv`, from `src/make_submission.py` (also logs run B15) |
| Other error-analysis outputs | `figures/calibration_by_session.png` and `results/error_analysis/*.csv`, from `src/error_analysis.py` |

## 5. Seeds and determinism
- One seed controls every random step. `run_all.py --seed` sets the `IML_SEED` environment variable,
  and `src/baselines.py` reads it into `SEED` (default 0). The seed is recorded in each row of
  `experimental_results.csv`.
- `SEED` is used for the inner grouped split that chooses C (`GroupShuffleSplit`), the shuffled
  row-level `KFold` in experiment E3, and the participant bootstrap (1000 resamples) in
  `src/error_analysis.py`.
- `GroupKFold` and the model fits (lbfgs logistic regression, LDA, linear SVM) have no random step.
- Remaining non-determinism: only the `runtime_s` column changes between runs. A clean rebuild
  reproduced every other cell of `experimental_results.csv`, and `predictions/submission.csv`
  byte for byte.
- Hidden warnings: on this machine (macOS arm64, NumPy 2.0.2), NumPy's matrix multiply raises
  `RuntimeWarning: divide by zero / overflow / invalid value encountered in matmul` thousands of
  times during scikit-learn fits. `run_all.py` hides only these three messages; all other warnings
  still appear. They do not affect the results: refitting the models with an independent Newton
  solver gave the same log-loss to within about 0.00001, and the outputs are identical with and
  without the filter. Running a script in `src/` directly does not apply the filter.

## 6. Methods used
All models are classical methods taught in lectures (guide, Table 3). No neural networks, deep
learning, pretrained or foundation models are used.

| Method | Where used | Lecture |
|---|---|---|
| Constant (prior) predictor, `DummyClassifier` | Baseline B01 | Trivial baseline required by the guide |
| Expected-value rule (no training) | Baseline B02 | Benchmark from the course starter notebook |
| L2-regularised logistic regression | Baseline B03, experiments E1–E3, final model (B15) | Logistic regression |
| Linear discriminant analysis | Baseline B04 | Discriminant functions and Fisher's LDA; probabilistic generative classifiers |
| Linear support vector machine | Baseline B05 | Support vector machines |

Every model is a scikit-learn pipeline of `StandardScaler` and the model, fitted on training folds
only. Validation is 5-fold `GroupKFold` by participant, and C is chosen inside each training fold.

## 7. Sources and adapted code
- scikit-learn 1.6.1 (models, pipelines, cross-validation, metrics)
- pandas 2.3.3 (data handling)
- NumPy 2.0.2 (numerical arrays)
- matplotlib 3.9.4 (figures)
- Course starter notebook `track_b_starter.ipynb` (dropping `realised_payout_inr`, grouped
  validation, the constant and expected-value baselines, and the submission format checks)

## 8. Declaration
I confirm that this submission is my own individual work and that I can explain every part of it.

## Generative AI use
Claude Code was used for writing and debugging parts of the Python code. Claude (chat) was used to explain certain
concepts (GroupKFold, ROC-AUC) and edit draft language of the report text, which I take responsibility for.
