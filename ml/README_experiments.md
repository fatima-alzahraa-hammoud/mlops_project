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

Both runs: code at commit `0f14213`, network `net` (the AIDE500 Task 1 CNN, "A0"), Adam, lr 0.001,
weight decay 0.0001, batch 128, 15 epochs, seed 42. Only the training data differs: each run records the
dataset it really used (tag `dataset_version` and the DVC hash), independently of the pointer in that commit.

| Run | Dataset (DVC hash) | Train patches | Best epoch (valid) | Valid macro-F1 | **Test macro-F1** | Test accuracy | Registered |
| :-- | :-- | --: | :-: | :-: | :-: | :-: | :-- |
| [`baseline-net-v1`](https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow/#/experiments/1/runs/307f39b24719412f92c3a8a177eca46f) | v1 (`83644199…`) | 5 619 | 13 | 0.8990 | **0.8899** | 0.8942 | version 4 |
| [`candidate-net-v2`](https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow/#/experiments/1/runs/65c538555a8b4bafbb30f71e0229b788) | v2 (`e69680b0…`) | 10 605 | 13 | 0.9019 | **0.9441** | 0.9424 | version 5 |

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
gains the most (+0.086). Each run on DagsHub is ONE run that holds the parameters, the tags (git SHA,
dataset version, DVC hash), the per-epoch curves, the test metrics, the confusion matrix
(`confusion_matrix.png`), the per-rule report (`classification_report.json`) and the registered model
(YOLO + this CNN).

Scoring the registered versions back from the registry (`python ml/evaluate.py --model-version N`, the
path the CT workflow uses) gives the same numbers: version 4 → 0.8899, version 5 → 0.9441. Version 5 also
works as the full app pipeline (YOLO + CNN): 18 rules found on `samples/page_2.jpg`.

**Reproducibility.** On the same machine, training is reproducible: each of these runs was done twice
with the same code, data and seed and gave identical numbers at every epoch (the first pair of runs used two
MLflow runs per training, one for training and one for registering; they were replaced by these single runs
and deleted). **Across machines it is not exact:** the same recipe trained by the CT workflow on GitHub's
machine (below) gave 0.9350 instead of 0.9441, with its best epoch at 9 instead of 13. Different processors
add up floating-point numbers in a slightly different order, so the training path drifts. The difference
(about 0.01) is the run-to-run variation of this model, which is why the gates use a quality floor and a
minimum improvement instead of comparing exact numbers.

## The old champion (version 1) is not a valid reference

Version 1 is the AIDE500 A0 model, registered as the first `champion` before the datasets existed. It was
trained on the original Roboflow export, which contains the same pages and word crops uploaded twice under
different names: **18 of its training pages are copies of test images** (see `ml/README_data.md`). Its test
score (0.9432) is therefore inflated, and comparing a candidate against it would be unfair. We retire it as
a reference and treat the first decision as a **first release** (no valid champion).

## Decision

Applying the gates (`ml/decide.py`) to the two experiment runs:

| Candidate | Against | Result |
| :-- | :-- | :-- |
| Version 4 (v1 baseline, 0.8899) | no valid champion | Below the 0.90 floor: would be rejected |
| Version 5 (v2 candidate, 0.9441) | no valid champion | Passes the floor: first release |

Decision: the production model is **`net` trained on dataset v2**. It is the only configuration that passes
the floor on the honest test set, and it beats the v1 baseline by +0.054 macro-F1 with the same network and
settings, which shows the effect of the new data. Versions 4 and 5 are experiment runs, registered as
candidates (`approved=false`): only the promotion step of the continuous-training workflow approves a model.

## Promotion by the continuous-training workflow (initial release)

The decision was applied by the CT workflow (`ct.yml`, `ml/ct.py`), which trains its own candidate on the
selected dataset version and promotes it through the gates, so the production model has a complete,
recorded history.

| | |
| :-- | :-- |
| CT run | [GitHub Actions run #1](https://github.com/fatima-alzahraa-hammoud/mlops_project/actions/runs/48860051835) on `main` (commit `bbaa50c`), 2026-12-11, inputs: dataset `v2`, 15 epochs, `tajweed-pipeline` |
| Data | DVC version v2 (`e69680b0…`) pulled from Azure and validated: all 11 checks OK |
| Champion before | version 1, test macro-F1 0.9432, **not a valid reference** (trained on `aide500-v27`) → first release |
| Candidate | [`ct-net-v2`](https://dagshub.com/fatima-alzahraa-hammoud/mlops_project.mlflow/#/experiments/1/runs/9b151430ad6e40349ab94a410ae3dce3), registered as **version 6**: best epoch 9 (valid macro-F1 0.8986), **test macro-F1 0.9350**, accuracy 0.9315 |
| Decision | **PROMOTED**: "first release: candidate macro_f1=0.9350 passes the floor" (tags `ct_decision`, `ct_reason`, `ct_champion_before`, `ct_champion_after` on the run) |
| Live check | the live app reloaded, `/model-info` reports version 6, smoke test passed with a real prediction |

**Production model (champion): version 6.**

Version 6 test F1 per rule: Idgham Bighunnah 0.929, Idgham Bilaghunnah 0.931, Idgham Mimi 0.981,
Ikhfa 0.916, Ikhfa Syafawi 0.926, Iqlab 0.940, Izhar 0.913, Izhar Syafawi 0.943.

Why version 6 and not version 5: CT never promotes an existing experiment run; it trains a fresh candidate
from the selected training split and puts that one through the gates (as the brief describes). Version 5 is
the same recipe trained on a laptop; it stays an unapproved candidate and can never reach production (the
rollback workflow refuses unapproved versions).

### What we tried before falling back to this decision
The brief's story starts with a v1 baseline as the initial champion, but the v1 baseline is just below the
floor. Instead of lowering the floor (not allowed after seeing results), we tried one improvement, chosen
for a reason fixed in advance: the BatchNorm network `net_bn` ("A6"), the best model on **valid** in AIDE500.
Rule decided before the run: keep it only if its **valid** macro-F1 beats the baseline's (0.8990).
Result: best valid macro-F1 **0.8878** (epoch 13; it reached 100 % training accuracy from epoch 12, i.e. it
overfits the smaller v1 set). It did not qualify, so **its test score was never looked at** (the file was
deleted unread), and no further variants were tried: trying models until one passes on test would be tuning
on the test set. This check ran locally, without MLflow, because it was only a decision on valid.

## The YOLO detector: its own MLflow run

The app's model has two parts: YOLO11s **finds** the rule boxes (one class, "rule") and the CNN
**names** them. Up to version 6 the detector was the AIDE500 one, copied into every registered
version with no record of its own. It also has the same problem as the first champion: it was trained
on the original Roboflow export, which contains copies of test pages, so its test score is inflated.

We therefore retrain it on dataset v2 with `ml/train_yolo.py` and log it as **its own MLflow run**
(experiment `tajweed-detector`, run `yolo-detector-v2`):

| | |
| :-- | :-- |
| Recipe | Same as AIDE500, so only the data changes: YOLO11s from the COCO weights, 50 epochs, 640 px, batch 4, AdamW lr 0.002, seed 0, one class, only the boxes of our 8 rules, no left-right flips (Arabic is read right to left) |
| Protocol | Train on train; Ultralytics keeps the best epoch on **valid** (mAP50-95); `best.pt` is scored **once** on the held-out **test** pages |
| Logged | tags (`git_sha`, `dataset_version`, `dvc_md5`), the recipe, 50 epochs of losses / precision / recall / mAP, `best_epoch`, `best_valid_*`, `test_*`, and the files `weights/best.pt`, `results.csv`, training plots |
| Where it runs | Once, on a laptop GPU (RTX 5070, about 1.5 h). GitHub runners only have a CPU, so CT never retrains the detector |

**How the pipeline gets it.** `params.yaml` names the detector run (`detector.run_id`). CT downloads
`weights/best.pt` from that run and packs it with the CNN it trains; each registered version records it
in the tag `detector_run_id`. Changing `detector.run_id` is a reviewed pull request, like the gates.

**Its gate, fixed before training** (`params.yaml` `detector`, applied by `new_detector_decision`): when the
configured detector is not the champion's, CT trains a candidate with it, and the candidate replaces the
champion only if

1. the detector's **test mAP@0.5 ≥ 0.55** (the AIDE500 detector reached about 0.6–0.68; below 0.55 it is
   not used), and
2. the CNN passes its 0.90 floor and is **not worse than the champion's by more than 0.005** (no regression).

The new detector is not compared with the old one, whose test score is inflated (same reason as for
version 1).

## Limitations
- The YOLO detector is trained once on a GPU and changed only through `params.yaml` (see above);
  continuous training retrains only the CNN. Detector quality is gated by its own floor, not by the CNN's
  macro-F1.
- The valid split is small (462 patches, only 18 for Ikhfa Syafawi), so valid macro-F1 moves by about ±0.02
  between epochs; the best-epoch choice is noisy.

## Reproduce

    git checkout data-v1 -- data/pages.dvc && dvc checkout      # or data-v2
    python ml/train.py --data data/pages --arch net --epochs 15 --register --yolo-weights <yolo .pt>

The detector (GPU environment with the CUDA build of PyTorch, see `ml/train_yolo.py`):

    python ml/train_yolo.py --data data/pages --device 0
    python ml/evaluate.py --data data/pages --alias champion
    git checkout HEAD -- data/pages.dvc && dvc checkout         # back to the branch's version

`git checkout <tag> -- data/pages.dvc` also stages the pointer: put it back (last line) before committing.
