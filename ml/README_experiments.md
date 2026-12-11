# Experiments

All runs are tracked on the shared MLflow server (DagsHub), experiment **`tajweed-training`**:
https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow/#/experiments/1

## Primary metric: macro-F1 on the held-out test patches (higher is better)

The CNN names the Tajweed rule of each box the detector finds. We measure it on the **test split**
(216 pages, 1 824 rule patches), which is identical in every dataset version and never used for
fitting, epoch selection or tuning (the best epoch is chosen on **valid**).

**Why macro-F1:** the 8 rules are unbalanced (in test: Ikhfa 386 boxes, Ikhfa Syafawi 77). Macro-F1 is
the F1 score of each rule averaged with equal weight, so a model cannot score well by being good only
at the common rules. For the people using the app (students checking which rule applies to a word),
a rare rule named wrongly is as harmful as a common one: it teaches the wrong rule.
Accuracy and per-rule F1 are logged too, for analysis.

## Quality gates (fixed in `params.yaml` before any training, applied by `ml/decide.py`)

| Gate | Value | Why |
| :-- | :-- | :-- |
| Quality floor | macro-F1 **≥ 0.90** | The AIDE500 models reached about 0.93: 0.90 separates a working model from a broken or undertrained one. Below it, too many rule boxes (about 1 in 10 or more) would be named wrongly. Nothing below the floor is ever approved, even if it is better than the current champion. |
| Minimum improvement | **+0.005** over the champion | A candidate replaces the champion only if it is clearly better, not because of noise. |
| First release | floor only | When there is no valid champion, a candidate only has to pass the floor. |

The gates were not changed after seeing any result.

## Runs

Both runs: code at commit `bab616e`, network `net` (the AIDE500 Task 1 CNN, "A0"), Adam, lr 0.001,
weight decay 0.0001, batch 128, 15 epochs, seed 42. Only the training data differs.

| Run | Dataset (DVC hash) | Train patches | Best epoch (valid) | Valid macro-F1 | **Test macro-F1** | Test accuracy | Registered |
| :-- | :-- | --: | :-: | :-: | :-: | :-: | :-- |
| [`baseline-net-v1`](https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow/#/experiments/1/runs/94262327368246aea57aa184e2570ccd) | v1 (`83644199…`) | 5 619 | 13 | 0.8990 | **0.8899** | 0.8942 | version 2 |
| [`candidate-net-v2`](https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow/#/experiments/1/runs/ef86246fc3ec43ecabf61d31747c26fc) | v2 (`e69680b0…`) | 10 605 | 13 | 0.9019 | **0.9441** | 0.9424 | version 3 |

Test F1 per rule:

| Rule | v1 baseline | v2 candidate |
| :-- | :-: | :-: |
| Idgham Bighunnah | 0.885 | 0.926 |
| Idgham Bilaghunnah | 0.892 | 0.944 |
| Idgham Mimi | 0.942 | 0.990 |
| Ikhfa | 0.896 | 0.940 |
| Ikhfa Syafawi | 0.833 | 0.919 |
| Iqlab | 0.872 | 0.947 |
| Izhar | 0.905 | 0.939 |
| Izhar Syafawi | 0.894 | 0.947 |

More data (v2 = v1 + 682 new training pages) improves **every** rule; the rarest rule, Ikhfa Syafawi,
gains the most (+0.086). Each run on DagsHub holds the confusion matrix (`confusion_matrix.png`), the
per-rule report (`classification_report.json`), the per-epoch curves and the model.

Scoring the registered versions back from the registry (`python ml/evaluate.py --model-version N`, the
path the CT workflow uses) gives the same numbers: version 2 → 0.8899, version 3 → 0.9441.

## The old champion (version 1) is not a valid reference

Version 1 is the AIDE500 A0 model, registered as the first `champion` before the datasets existed. It was
trained on the original Roboflow export, which contains the same pages and word crops uploaded twice under
different names: **18 of its training pages are copies of test images** (see `ml/README_data.md`). Its test
score (0.9432) is therefore inflated, and comparing a candidate against it would be unfair. We retire it as
a reference and treat the first decision as a **first release** (no valid champion).

## Decision

Applying the gates (`ml/decide.py`):

| Candidate | Against | Result |
| :-- | :-- | :-- |
| Version 2 (v1 baseline, 0.8899) | no valid champion | **Rejected:** below the 0.90 floor |
| Version 3 (v2 candidate, 0.9441) | no valid champion | **Approved:** first release, passes the floor |

**Production model: version 3** (`net` trained on dataset v2). It is the only model that passes the floor on
the honest test set, and it beats the v1 baseline by +0.054 macro-F1 with the same network and settings,
which shows the effect of the new data. The promotion (tag `approved=true`, alias `champion` → 3, reload of
the live app) is done by the continuous-training workflow.

### What we tried before falling back to this decision
The brief's story starts with a v1 baseline as the initial champion, but the v1 baseline is just below the
floor. Instead of lowering the floor (not allowed after seeing results), we tried one improvement, chosen
for a reason fixed in advance: the BatchNorm network `net_bn` ("A6"), the best model on **valid** in AIDE500.
Rule decided before the run: keep it only if its **valid** macro-F1 beats the baseline's (0.8990).
Result: best valid macro-F1 **0.8878** (epoch 13; it reached 100 % training accuracy from epoch 12, i.e. it
overfits the smaller v1 set). It did not qualify, so **its test score was never looked at** (the file was
deleted unread), and no further variants were tried: trying models until one passes on test would be tuning
on the test set. This check ran locally, without MLflow, because it was only a decision on valid.

## Limitations
- The YOLO detector (which finds the rule boxes) is trained once (AIDE500, GPU) and stays fixed; continuous
  training retrains only the CNN. Detection quality is not part of the promotion metric.
- The valid split is small (462 patches, only 18 for Ikhfa Syafawi), so valid macro-F1 moves by about ±0.02
  between epochs; the best-epoch choice is noisy.

## Reproduce

    git checkout data-v1 -- data/pages.dvc && dvc checkout      # or data-v2 / dev
    python ml/train.py --data data/pages --arch net --epochs 15 --register --yolo-weights <yolo .pt>
    python ml/evaluate.py --data data/pages --model-version 3
