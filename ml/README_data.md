# Data

## Source and license

| | |
| :-- | :-- |
| Dataset | **Deteksi Hukum-Hukum Tajwid** (Tajweed rule detection), Roboflow Universe |
| URL | https://universe.roboflow.com/nurhalizah-lxhpk/deteksi-hukum-hukum-tajwid/dataset/27 |
| Snapshot | **Version 27**, exported in YOLOv8 format on **2025-12-05** (Roboflow export "v27 2025-08-06 8:22pm") |
| License | **CC BY 4.0** (attribution: workspace `nurhalizah-lxhpk` on Roboflow Universe) |
| Content | Quran page images, 640×640, with a box for every Tajweed rule occurrence; 35 rule classes (`data.yaml`). We use 8 of them (Noon Sakinah / Tanween / Meem Sakinah rules). |
| Pre-processing by Roboflow | Resize to 640×640 (stretch). Training images were augmented by Roboflow: **3 versions of each source page** (rotation ±10°, brightness ±20 %, exposure ±12 %, blur ≤ 0.7 px). |

The raw export is not in Git. DVC stores every version in our Azure Blob Storage
(`azure://dvc` on storage account `tajweeddvc9109cfbd`); Git stores only the pointer `data/pages.dvc`.

## Versions

| Version | Git tag | Commit | DVC hash (`data/pages.dvc`) | Files | Train (files / source pages) | Valid | Test |
| :-- | :-- | :-- | :-- | --: | --: | --: | --: |
| **v1** | `data-v1` | `15a80d1` | `83644199d937db4cde4580acbcb87f78.dir` | 5 562 | 2 130 / 691 | 434 / 423 | 216 / 214 |
| **v2** | `data-v2` | `a14a832` | `e69680b08454aab6644da3c63b4a32fb.dir` | 9 942 | 4 320 / 1 373 | 434 / 423 | 216 / 214 |

(File counts include images, labels, `data.yaml` and `dataset_info.json`.)

**What changed from v1 to v2:** new labeled pages arrived. v2 adds **batch 2: 682 new training
source pages** (2 190 files with their augmented copies). Valid and test are unchanged.

The source is a single static export, so new data is **simulated with reproducible batches**
(as the brief allows): the training source pages are shuffled with seed 42 and cut in two halves.
v1 = batch 1, v2 = batch 1 + batch 2. Each version folder contains `dataset_info.json` with its
version, seed, counts and the exact list of training source pages.

## Split design

| Split | Role | Same in v1 and v2? |
| :-- | :-- | :-- |
| `train` | Fitting the model (CNN patches are cut from these pages) | No: grows from batch 1 to batch 1 + 2 |
| `valid` | Choosing the best epoch only | Yes |
| `test` | **Held-out evaluation set**: the champion and a candidate are scored on these same pages. Never used for fitting or tuning. | **Yes** |

- **Batches are made of source pages, not files.** Roboflow names augmented copies
  `<page>.rf.<hash>.jpg`; all copies of a page stay in the same batch, so a version never holds part of a page.
- **Train / evaluation separation: duplicates removed.** Roboflow split the pages before
  augmenting, but the dataset itself contains the **same page or word crop uploaded twice under
  different file names** (e.g. `112_jpg` in train is the same Quran page as `108_jpg` in test).
  File names cannot reveal this, so `build_dataset.py` compares the images: each image is cropped
  to its ink (dark pixels), resized to 64×64, and every training image is correlated with every
  valid and test image. A training page is a duplicate when:
  - full page (≥ 10 boxes): correlation ≥ 0.8 **and** at least 70 % of its boxes have the same rules;
  - word crop: correlation ≥ 0.9, or correlation ≥ 0.6 and ≥ 70 % same rules.

  Duplicate training pages are **removed from training** with all their augmented copies (the
  valid and test sets stay untouched, so the test fingerprint does not change). **64 training
  source pages** were removed: **18 were copies of test images**, 46 of valid images
  (27 of them in batch 1, 37 in batch 2). Each version lists them, with the matching image and
  scores, in `dataset_info.json["excluded_train_pages"]`.

  How the thresholds were set (pairs checked by eye): real duplicates score 0.68–1.00, some
  identical word crops are even annotated with different rules (correlation 1.0, rules differ);
  different full pages printed with the same mushaf frame reach 0.80 but with different rules;
  400 random pairs reach at most 0.37; two different photos of the same word (e.g. "حم", which opens
  7 surahs) score about 0.44 and are not removed. Where unsure (a few word crops with the same rules
  at 0.6–0.8), we removed the training copy: losing a training crop costs little, a leaked test
  image would make the evaluation dishonest.

  A first version of the datasets missed most of these (it only compared images whose file names
  matched); it was replaced before use. The data validation step (`ml/validate_data.py`) checks the
  separation again on every version.
- **Pre-processing for evaluation is separate from training.** Augmentation, if any, happens only
  inside the training code; the test pages are used as exported.
- Time order is not relevant for this data (Quran pages, no chronology).

## Data validation

Before any training, `ml/validate_data.py` checks the selected version (step 1 of continuous
training). It exits with **0** when every check passes and **1** on any error, so the workflow
stops before anything is trained or promoted.

    python ml/validate_data.py --data data/pages --expect-version v2 --report reports/data_validation.json

| # | Check | Fails when |
| :-: | :-- | :-- |
| 1 | Structure | `data.yaml`, `dataset_info.json` or one of `{train,valid,test}/{images,labels}` is missing |
| 2 | Version | `dataset_info.json` does not hold the version asked with `--expect-version` |
| 3 | Classes | `data.yaml` does not have 35 classes including our 8 rules |
| 4 | Pairs | an image has no label file, or a label file has no image |
| 5 | Images | an image cannot be opened, or is not 640×640 |
| 6 | Label lines | a line is not `class x y w h`, the class is not in 0..34, a value is outside [0, 1], `w` or `h` is 0, or the box leaves the page (1 % tolerance) |
| 7 | Rule coverage | one of the 8 rules has fewer than 50 boxes in train or 10 in test |
| 8 | Shared files | the same file name is in two splits |
| 9 | Near-duplicates | a train image is a near-copy of a valid/test image, with the **same function and thresholds as the builder** (`duplicates_of_eval_pages`) |
| 10 | Frozen test set | the SHA-256 of `test/` differs from `data.test_fingerprint` in `params.yaml` |
| 11 | Empty label files | **warning only**: counted and reported, the run goes on |

The thresholds and the test fingerprint are in `params.yaml` (`data:`), so changing them goes
through a reviewed pull request. Recompute the fingerprint with
`python ml/validate_data.py --data data/pages --print-fingerprint`. The JSON report holds the
image counts, the boxes of each rule per split, the duplicates found, and every error and warning;
the CT workflow keeps it and logs it to MLflow. The tests are in `tests/test_data_validation.py`.

## Reproduce

Rebuild a version from the Roboflow export (gives the same DVC hash):

    python ml/build_dataset.py --version v1 --source "<Deteksi Hukum-Hukum Tajwid.v27i.yolov8>"
    dvc add data/pages

Get a stored version (needs the SAS token, see below):

    git checkout data-v1 -- data/pages.dvc     # or data-v2
    dvc pull

Access: each team member sets the container SAS token once, locally (never committed):

    dvc remote modify --local myazure sas_token "<token>"

GitHub Actions reads it from the repository secret `AZURE_STORAGE_SAS_TOKEN`.

## Verifying an upload

On a slow connection, `dvc push` can time out on some files (`WinError 121`). After such errors,
`dvc status -c` may still report the remote as complete, because DVC trusts its local record of
what was pushed. This happened for our first push: 116 of 10 308 objects were missing.
The reliable checks are:

- compare the blobs in the container with the local cache, e.g.
  `az storage blob list --account-name tajweeddvc9109cfbd -c dvc --auth-mode key --num-results "*"`
  (every object listed in a version's `.dir` file must be there: 5 516 for v1, 9 842 for v2), and
- a **clean pull**: check out `data-v1` in a fresh folder (empty cache) and run `dvc pull`.
  Done on 2026-12-11 for the final v1: 5 562 files, `dvc status` up to date.

Retrying with fewer parallel transfers (`dvc push -j 2`) also helps on slow connections.
