# Estimating Poses of Hands Interacting with Objects Using Transformers

Project 1 of Advanced Machine Learning (PoliTO, A.Y. 2026-27). The starting model is
[HaMeR](https://github.com/geopavlakos/hamer) (Pavlakos et al., CVPR 2024) and the dataset is
a 10% slice of DexYCB.

This README explains how to set up the project folder: where to put HaMeR, its weights,
MANO, the dataset and the calibration files, and how to name them. All scripts look for files
at **paths relative to the repo root** (defined in `config.py`). If you follow the layout
below, you do not need to change any path in the code.

---

## 1. Final folder layout

At the end of the setup the repo root must look like this. Entries marked `(no git)` are
excluded from git (see `.gitignore`) and must be downloaded or created by hand.

```
transformer-hand-object-interaction/        <- repo root: run everything from here
├── config.py                               <- all project paths
├── hamer_dataset.py, hamer_utils.py, gt_mesh.py, calibration.py
├── infer_hamer.py, train_hamer.py
├── tools/convert_mano_pkl.py
├── tests/
├── sweeps/finetune.yaml
├── requirements.txt
│
├── venv/                                   (no git) Python environment
│
├── datasets/                               (no git)
│   ├── dex-ycb-10pct/                      <- the 100 DexYCB sequences
│   │   ├── 20200709_141754/                <- one sequence
│   │   │   ├── meta.yml
│   │   │   ├── pose.npz
│   │   │   ├── 836212060125/               <- one camera (8 in total, named by serial)
│   │   │   │   ├── color_000000.jpg
│   │   │   │   ├── aligned_depth_to_color_000000.png
│   │   │   │   ├── labels_000000.npz
│   │   │   │   └── ...
│   │   │   └── ... (7 more cameras)
│   │   └── ... (99 more sequences)
│   └── calibration/                        <- DexYCB "calibration" package
│       ├── intrinsics/
│       │   ├── 836212060125_640x480.yml    <- one per camera (8 files)
│       │   └── ...
│       ├── mano_20200709_140042_subject-01_right/
│       │   └── mano.yml                    <- subject's MANO betas
│       ├── ... (10 mano_* folders, one per subject)
│       └── extrinsics_*/                   <- not used, can stay
│
├── third_party/                            (no git)
│   └── hamer/                              <- cloned HaMeR repo
│       ├── hamer/                          <- the Python package
│       ├── setup.py
│       └── _DATA/
│           ├── hamer_ckpts/
│           │   ├── model_config.yaml
│           │   ├── dataset_config.yaml
│           │   └── checkpoints/hamer.ckpt  <- pretrained weights
│           ├── vitpose_ckpts/              <- demo only, not used
│           └── data/
│               ├── mano_mean_params.npz
│               └── mano/
│                   ├── mano_v1_2/          <- original MANO download
│                   │   └── models/MANO_{RIGHT,LEFT}.pkl
│                   ├── MANO_RIGHT.pkl      <- converted (step 5)
│                   └── MANO_LEFT.pkl       <- converted (step 5)
│
├── predictions/                            (no git) output of infer_hamer.py
├── checkpoints/                            (no git) output of train_hamer.py
└── wandb/                                  (no git) local wandb logs
```

The names that matter (the code looks for them exactly like this):

| What | Path (from the repo root) | Constant in `config.py` |
|---|---|---|
| DexYCB sequences | `datasets/dex-ycb-10pct/` | `DEXYCB_DIR` |
| DexYCB calibration | `datasets/calibration/` | `CALIB_DIR` |
| HaMeR repo | `third_party/hamer/` | `HAMER_DIR` |
| HaMeR data | `third_party/hamer/_DATA/` | `HAMER_DATA_DIR` |
| Pretrained weights | `third_party/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt` | `HAMER_CKPT` |
| Converted MANO | `third_party/hamer/_DATA/data/mano/MANO_{RIGHT,LEFT}.pkl` | `MANO_DIR` |

---

## 2. Requirements

- Linux, Python **3.12**
- NVIDIA GPU with CUDA. We used an RTX 5070 Ti (16 GB, sm_120) with
  **torch 2.15.0+cu132**: GPUs of this generation need a torch build with CUDA 13.x.
- Disk space: about 25 GB (dataset ~13 GB, HaMeR data ~6.5 GB, plus the downloaded
  archive, which can be deleted after extraction).

---

## 3. Python environment

From the repo root:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install wandb          # needed by train_hamer.py; not listed in requirements.txt
```

`requirements.txt` already pins torch 2.15.0. If your GPU needs a different CUDA build,
install torch/torchvision from the PyTorch website first, then the rest.

**Check:**
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
must print the torch version and `True`.

> Every time you open a new terminal, activate the venv again with `source venv/bin/activate`
> (or with the full path, e.g.
> `source "/home/<user>/.../transformer-hand-object-interaction/venv/bin/activate"`).
> Watch out for typos in the path: if the venv is not active, Python will not find torch.

---

## 4. HaMeR: code and weights

HaMeR is not on PyPI: clone it into `third_party/` and install it in *editable* mode, so
Python uses the files of the cloned folder directly instead of copying them.

```bash
git clone --recursive https://github.com/geopavlakos/hamer.git third_party/hamer
pip install -e third_party/hamer --no-deps
```

`--no-deps` prevents pip from reinstalling torch and the other libraries already in the venv.
detectron2, mmcv and xtcocotools are not needed: they are only used by the demo.

Then download the HaMeR data (weights + support files) **inside `third_party/hamer/`**:

```bash
pip install gdown            # the script downloads from Google Drive with gdown
cd third_party/hamer
bash fetch_demo_data.sh      # downloads and extracts hamer_demo_data.tar.gz -> creates _DATA/
cd ../..
```

If the Google Drive download fails, `fetch_demo_data.sh` contains a commented-out `wget`
alternative: download the file with `wget`, then run only the `tar` line.

**Check:** these files exist:
`third_party/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt` and
`third_party/hamer/_DATA/data/mano_mean_params.npz`.

> **Warning:** the repo root must not contain a folder named `hamer/` (not even an empty one).
> Python would find it before the installed package and `import hamer` would break. Check:
> `python -c "import hamer; print(hamer.__file__)"` must print a path inside
> `third_party/hamer/hamer/`.

---

## 5. MANO

MANO is the parametric hand model. It must be downloaded by hand from the official website,
because it requires registration and accepting the license.

1. Register at <https://mano.is.tue.mpg.de/> and download **"Models & Code"** (`mano_v1_2.zip`).
2. Extract the archive into `third_party/hamer/_DATA/data/mano/`, so that
   `third_party/hamer/_DATA/data/mano/mano_v1_2/models/MANO_RIGHT.pkl` (and `MANO_LEFT.pkl`) exist.
3. **Convert the pkl files.** The original files contain objects from the `chumpy` library,
   which cannot be installed with Python 3.12 + numpy 2. The script turns them into plain
   numpy arrays:

   ```bash
   python tools/convert_mano_pkl.py \
     third_party/hamer/_DATA/data/mano/mano_v1_2/models/MANO_RIGHT.pkl \
     third_party/hamer/_DATA/data/mano/MANO_RIGHT.pkl
   python tools/convert_mano_pkl.py \
     third_party/hamer/_DATA/data/mano/mano_v1_2/models/MANO_LEFT.pkl \
     third_party/hamer/_DATA/data/mano/MANO_LEFT.pkl
   ```

**Check:** `python -m tests.test_load_hamer` loads HaMeR on the GPU and prints the output
shapes. The warnings about timm, `torch.cross` and Triton are harmless.

---

## 6. DexYCB dataset (10%) and calibration

1. Put the 100 sequences in **`datasets/dex-ycb-10pct/`**. Each subfolder is a sequence
   (e.g. `20200709_141754/`) with `meta.yml`, `pose.npz` and 8 folders, one per camera,
   containing `color_*.jpg`, `aligned_depth_to_color_*.png` and `labels_*.npz`.
2. The 10% slice **does not include** the camera intrinsics or the subjects' MANO betas:
   they come from the DexYCB `calibration` package (from the official DexYCB website,
   <https://dex-ycb.github.io/>). Extract it into **`datasets/calibration/`**, so that these exist:
   - `datasets/calibration/intrinsics/<serial>_640x480.yml` (8 files, one per camera);
   - `datasets/calibration/mano_<date>_<time>_subject-XX_right/mano.yml` (10 folders).

**Check:**
```bash
ls datasets/dex-ycb-10pct | wc -l        # 100
ls datasets/calibration/intrinsics       # 8 *_640x480.yml files
python -m tests.test_calibration         # projects joint_3d with the intrinsics and compares with joint_2d
```

### Loading frames

`hamer_dataset.py` provides two datasets that share the same sequence split.
`DexYCBDataset` returns full frames, including frames without a hand. Use
`collate_hoi` for batches because object counts vary. For training and inference,
`hamer_utils.load_split(model_cfg, split)` returns the full split and its
`HamerDexYCB` wrapper. The wrapper skips unannotated frames, reads only the
fields needed for HaMeR and works with the default PyTorch collator.

---

## 7. Final check

From the repo root, with the venv active:

```bash
python -m tests.test_load_hamer      # HaMeR loads and runs on the GPU
python -m tests.test_calibration     # intrinsics and betas are correct
python -m tests.check_pretrained     # pretrained HaMeR on 8 test frames
```

If all three succeed, the environment is ready.

---

## 8. Using the scripts

All scripts are run **from the repo root**.

- **Inference** (Part 2a, pretrained HaMeR):
  ```bash
  python infer_hamer.py --split test --run hamer_pretrained
  ```
  writes `predictions/hamer_pretrained/test.npz` with `pred_verts`, `pred_joints`,
  `gt_verts`, `gt_joints` (meters, camera coordinates), plus `sequence`, `camera`, `frame` and `hand_side`.

- **Evaluation** of a saved inference result:
  ```bash
  python eval_hamer.py predictions/hamer_pretrained/test.npz --out predictions/hamer_pretrained/test_metrics.json
  ```
  Reports MPJPE/MPVPE, wrist-relative and Procrustes-aligned errors (mm), and normalized
  PCK AUC over thresholds from 0 to 50 mm for joints and vertices. The JSON output is
  optional; without `--out`, metrics are printed to the terminal.

  Metric definitions:
  - **MPJPE / MPVPE**: mean Euclidean error over all joints / mesh vertices in camera
    coordinates, without alignment (mm).
  - **RRJ / RRV**: mean error after subtracting the ground-truth and predicted wrist
    positions (joint 0) from their respective joints / vertices (mm).
  - **PAJ / PAV**: mean error after independently aligning each predicted joint / vertex
    set to its ground truth with an optimal similarity transform (rotation, translation,
    and uniform scale; no reflection) (mm).
  - **AUCJ / AUCV**: normalized area under the PCK curve for the unaligned errors;
    **AUCJ_pa / AUCV_pa** use the Procrustes-aligned errors instead. PCK is the fraction
    of points with error at or below each threshold, evaluated from 0 to 50 mm in 0.5 mm
    steps. AUC is normalized to the range 0–1.
  - **Metric direction**: lower is better for MPJPE, MPVPE, RRJ, RRV, PAJ, and PAV;
    higher is better for AUCJ, AUCV, AUCJ_pa, and AUCV_pa (and for PCK at any threshold).
    `n_samples` is a count, not a quality metric.
  - **n_samples**: number of frames evaluated.

- **Fine-tuning** (Part 2b): the ViT backbone stays frozen and only the `mano_head` is trained.
  ```bash
  wandb login                          # only once
  python train_hamer.py --epochs 4 --lr 4e-6 --batch_size 64
  ```
  Saves `checkpoints/<run>/best_head.pt` (head weights only, selected on the val split) and
  `history.json`.

- **Hyperparameter sweep** with wandb:
  ```bash
  wandb sweep sweeps/finetune.yaml
  wandb agent <entity>/<project>/<sweep_id> --count 15
  ```

The train/val/test split is done by sequence (80/10/10) with **seed 67**: always use the
same seed in every script, otherwise results are not comparable.

---

## 9. HOI tuning, training and inference

Use the project venv with HaMeR installed in editable mode, the pretrained
checkpoint, both converted MANO files and the DexYCB data described above.
Install the remaining packages with `python -m pip install -r requirements-hoi.txt`.
For local runs use `export WANDB_MODE=offline`. For online tracking run
`wandb login` and leave `WANDB_MODE` unset.

1. Run `python tune_hoi.py` to compare six learning rate and dropout pairs.
   Each trial starts from the same head initialization and sees the same
   shuffled sample order. The search samples up to 32 annotated frames per
   training sequence and evaluates the entire validation split. It caches
   pooled ViT features in memory once, so image augmentation is disabled.
   In W&B, compare runs in the same `hoi-search-...` group. The local
   `checkpoints/hoi-search-*.json` ranks the best validation losses across
   five epochs, with loss weights held fixed. Check the hand and object
   errors separately before choosing a setting.
2. Copy the selected `lr` and `dropout` into `CONFIG` in `hoi_training.py`.
   Run `python hoi_training.py` to train fresh heads on the full training split.
   Keep the crop factor and loss weights fixed for this comparison. Each
   run writes `best.pt`, `last.pt` and `history.json` in `checkpoints/hoi-<id>/`.
   The minimum coverage threshold applies only to training.
3. Run `python infer_hoi.py checkpoints/hoi-<id>/best.pt --split val` to verify
   the selected run. Replace `<id>` with the run ID. Use `--limit 16` for a
   small check and reserve `--split test` for the final model. Inference
   reads the checkpoint configuration, requires no W&B login and evaluates
   all annotated hands in the selected split regardless of coverage.

Predictions and a metrics summary are saved under `predictions/hoi-<id>/`.
The NPZ includes frame IDs, camera intrinsics, coverage, ground truth and
predictions. Coordinates use camera axes and meters. Quaternions use
`(w, x, y, z)`. The direct joint predictions are relative to the predicted
MANO wrist. `pred_joints` adds this wrist to recover absolute coordinates.
`pred_mano_joints` stores the separate MANO reconstruction. This evaluation
uses annotated hand boxes, handedness, calibrated shape parameters and
the known grasp-candidate category.
