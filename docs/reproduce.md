# Reproduce the matched PushT experiment

The two training recipes share the frame encoder, frame SIGReg, action-conditioned predictor, and difference-prediction loss. Their single change is the regularizer on the 8-dimensional difference embedding. Inputs to that branch are signed consecutive-frame differences resized to 112 × 112. A wood crop stays fixed within each episode.

With Epi enabled, a frozen CNN maps each difference image to 192 features. The ridge readout from those features to the centered difference embeddings gives a matrix (W). The score is (S = \tfrac{1}{2}\log_2\det(I+30W^\mathsf{T}W)). The loss contribution is (-0.1 S / S_0), where (S_0) is the initial mean across four batches. Both arms consume the same calibration batches, so the SIGReg arm accounts for the wrapper's initialization and data-order effects. Each was trained for 10 epochs with seed 3072 and batch size 64.

## Set up the upstream environment

Use a CUDA-capable Linux host and follow the [official MotionJEPA planning instructions](https://github.com/vivoTechResearch/motionjepa#installation-and-data) for the environment and EGL. The experiment used Python 3.11, CUDA 13.0 PyTorch 2.12.0, torchvision 0.27.0, Lightning 2.6.5, stable-worldmodel 0.1.1, and stable-pretraining 0.1.7.

```bash
export REPO_ROOT="$PWD" # from this repository
git clone https://github.com/vivoTechResearch/motionjepa.git ../motionjepa
export MOTIONJEPA_REPO="$(cd ../motionjepa && pwd)"
cd "$MOTIONJEPA_REPO"
git checkout d732c4fc3dc8f33ed0ff1992d29f0017ed583d14
conda env create -f environment.yml
conda activate motion-jepa

export STABLEWM_HOME=/absolute/path/to/data-and-checkpoints
export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
export LOCAL_DATASET_DIR="$STABLEWM_HOME/datasets"
```

Get `pusht_expert_train.h5` from the [dataset release](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/main) and put it in `$STABLEWM_HOME/datasets/`. The extracted file used here is 46,300,921,856 bytes and has SHA-256 `b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb`. Leave room for the compressed file, extraction, and training outputs. Run from the upstream checkout so the authors' asset paths resolve.

The [recorded BF16 parity check](../results/diagnostics/sigreg-wrapper-parity.json) compared the original experiment wrapper with the authors’ forward pass. The loss terms matched and the full pre-clipping gradient differed by about $5.7 \times 10^{-6}$ in relative L2. The scheduled first update had zero learning rate. A supplemental nonzero-learning-rate update had relative L2 difference below $10^{-4}$.

## Dataset loading and wood backgrounds

The pinned MotionJEPA checkout loads the PushT dataset through stable-worldmodel. Its wood augmentation code applies an episode-specific crop during training and planning. This repository configures those upstream components through the training wrappers and the CEM evaluator. The `src/data/` package marks that boundary.

## Train

Run the two-step smoke test first. It checks tensor alignment and captures early weighted gradients.

```bash
SMOKE=1 PUSHT_BACKGROUND=wood PUSHT_DIFFERENCE_REG=epi \
  MOTION_JEPA_LOG_ROOT="$STABLEWM_HOME/pusht-smoke" \
  python "$REPO_ROOT/src/train_ablation.py"
```

Then train each arm in its own output directory:

```bash
for regularizer in sigreg epi; do
  PUSHT_BACKGROUND=wood PUSHT_DIFFERENCE_REG="$regularizer" \
    MOTION_JEPA_LOG_ROOT="$STABLEWM_HOME/pusht-$regularizer" \
    python "$REPO_ROOT/src/train_ablation.py"
done
```

Use `PUSHT_BACKGROUND=clean` for the clean difference-Epi control with its own output directory. The adapter covers the difference-branch comparison with frame SIGReg fixed. Use the frame configs below for the separate frame-Epi recipes.

## Evaluate

Point to the upstream export's `weights.pt` (next to its `config.json`). Use a different output directory for each checkpoint. The two-start smoke panel checks the evaluator before the full run.

```bash
export PUSHT_CHECKPOINT=/absolute/path/to/exported/weights.pt
export PUSHT_EVAL_OUTPUT="$STABLEWM_HOME/eval-wood-epi"
export PUSHT_BACKGROUND=wood
SMOKE_EVAL=1 python "$REPO_ROOT/src/eval_cem.py"
EPOCH=10 python "$REPO_ROOT/src/eval_cem.py"
```

The full evaluator checks the 250 dataset rows, start indices, and reset seeds against the saved baseline. The goal offset is 25 steps and the evaluation budget is 50. CEM uses a five-model-step horizon with five actions per block, 300 sampled sequences, 30 elites, and 30 optimization iterations. The audit checks the action normalization against the dataset and confirms the same crop is applied to inputs and goals. Select `PUSHT_BACKGROUND=clean` to run the same physical tasks with clean images.

Training and evaluation used GPU-tested experiment code. The standalone adapters in this repo were syntax-checked and checked against the upstream source. Their GPU integration can be checked with the smoke commands above. Train checkpoints with the steps above and download the PushT dataset from its original release.

## Run a saved configuration

From the upstream checkout with the environment above, run:

```bash
export MOTION_JEPA_LOG_ROOT="$STABLEWM_HOME/runs/hybrid"
python "$REPO_ROOT/src/train.py" --config "$REPO_ROOT/configs/hybrid.yaml"
```

The three-epoch configs stop training after the third epoch, with the ten-epoch scheduler intact. The hybrid adds 0.1 times the native difference SIGReg contribution. Early batches and every 10,000th training batch include a weighted Diff-Epi gradient measurement before clipping. Use EPOCH=3 when evaluating the resulting checkpoint.

The frame configurations call the original experiment wrappers. For the epoch-2 replay set PUSHT_FRAME_EPI_RUN to the original run directory, PUSHT_RESUME_CHECKPOINT to its epoch-2 resume checkpoint, and CAUSAL_OUT to a new output directory. An uninterrupted run and a resumed run can differ when the resume checkpoint lacks RNG state.

## Run checkpoint diagnostics

Set PUSHT_TRAIN_CONFIG to the training run's config.yaml and DIAGNOSTIC_OUTPUT to a writable output directory. Use the same upstream checkout and dataset as evaluation.

- Set PUSHT_EPI_EPOCH10 and PUSHT_SIGREG_EPOCH10 to the exported weights for the historical comparator pair. Run diagnostics/state_probe.py, diagnostics/rollout_eval.py, or diagnostics/wood_swap.py. These commands share frame extraction and write frame-checks.json.
- Set PUSHT_EPI_EPOCH2 as well and run diagnostics/difference_probe.py to fit the signed state-delta probe. The probe episode split is disjoint even though the world model trained on a clip split.
- For diagnostics/geometry_and_grads.py set PUSHT_FIXED_BATCHES to the saved PyTorch batch list with pixels and episode_idx. Set PUSHT_GEOMETRY_CHECKPOINTS to a JSON object mapping model labels to exported weights. Optionally supply PUSHT_TRAIN_AUDIT to extract weighted losses and gradient samples from the training audit.

The diagnostic code requires CUDA and external checkpoints and batches. The recorded metric JSONs are available without those assets.
