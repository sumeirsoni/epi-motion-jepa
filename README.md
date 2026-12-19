# Epi-MotionJEPA: Geometric vs. prescriptive regularization on distractor PushT

This repository combines MotionJEPA's frame and difference branches with EpiWM's reservoir-based epiplexity regularizer. We test planning on PushT with clean frames and with the MotionJEPA authors' static wood backgrounds.

Frame Epi scored **8/250** on wood with a wood observer and **196/250** with a clean observer from initialization. Difference Epi at β_d = 0.1 scored **10/250** when trained and evaluated on wood and **230/250 (92%)** when trained and evaluated clean. Static wood cancels at pixels that stay fixed across frames. Moving edges can reveal or cover texture.

*Blog post soon.*

## Key findings

1. **The frame observer input mattered from initialization.** Giving the observer clean frames while keeping wood in the encoder and planner raised success from 8/250 to 196/250. Switching to a clean observer at the epoch-2 boundary yielded 9/250 after one more epoch. The starting checkpoint scored 112/250, and the same-wood replay fell to 33/250. This replay tests recovery after two epochs of wood training.
2. **The difference branch affected frame representations.** CEM plans in frame embedding space. With difference Epi, frame embeddings had negative held-out position-probe R², responded more strongly to wood swaps by cosine similarity, and lost to persistence at five steps. The difference regularizer may help the model retain motion while frame SIGReg can also reward variation across wood crops.
3. **Higher difference Epi weights helped on wood, with mixed results.** At epoch 3, β_d = 50 reached 70/250, compared with 6/250 at 0.1 and 153/250 for matched SIGReg. A clean difference observer at β_d = 50 reached 71/250 (47 gains and 46 losses). Observer-side wood leakage alone is unlikely to explain the gap in this setting. Adding difference SIGReg at one tenth of its native weight generally raised effective rank but reduced success to 24/250. The intervention also changed the training objective and gradients, so the result does not establish objective conflict.
4. **The losses favor different properties.** SIGReg encourages an isotropic embedding distribution. Epi rewards variation that a ridge readout from a fixed random reservoir can predict. The equal-budget results show an early performance gap. They leave open whether another schedule or a different observer could close it.

## Results

Planning uses the same 250 physical starts. The table links point to the ordered outcome JSONs. Each condition uses one training seed, and the panel was reused during development. The historical SIGReg checkpoint scored 188/250. The matched-wrapper ten-epoch checkpoint scored 187/250. The clean 230/250 run resumed after epoch 6 without saved RNG state.

### Ten-epoch runs

| Condition | Outcome | Successes | Rate |
| --- | --- | ---: | ---: |
| Historical SIGReg baseline (wood) | [JSON](results/main_250start/wood-sigreg-historical.json) | 188/250 | 75.2% |
| Matched SIGReg baseline (wood) | [JSON](results/main_250start/wood-sigreg.json) | 187/250 | 74.8% |
| Difference Epi, β_d = 0.1 (wood) | [JSON](results/main_250start/wood-diff-epi.json) | 10/250 | 4.0% |
| Frame Epi, wood observer | [JSON](results/main_250start/wood-frame-epi.json) | 8/250 | 3.2% |
| Epi on both branches (wood) | [JSON](results/main_250start/wood-full-epi.json) | 6/250 | 2.4% |
| Frame Epi, clean observer and wood encoder | [JSON](results/main_250start/wood-clean-frame-observer.json) | 196/250 | 78.4% |
| Frame Epi, clean training and planning | [JSON](results/main_250start/clean-frame-epi-epoch10.json) | 211/250 | 84.4% |
| Difference Epi, clean training and planning | [JSON](results/main_250start/clean-diff-epi-epoch10.json) | 230/250 | 92.0% |

### Epoch-2 observer switch

| Condition | Outcome | Successes | Rate |
| --- | --- | ---: | ---: |
| Starting checkpoint (epoch 2) | [JSON](results/epoch2_replay/wood-frame-epi-epoch2.json) | 112/250 | 44.8% |
| Same wood crop as encoder (epoch 3) | [JSON](results/epoch2_replay/baseline-control-replay-250.json) | 33/250 | 13.2% |
| Independent wood crop (epoch 3) | [JSON](results/epoch2_replay/baseline-independent-replay-250.json) | 5/250 | 2.0% |
| Clean frame observer (epoch 3) | [JSON](results/epoch2_replay/eval-clean_observer-250.json) | 9/250 | 3.6% |

### Three-epoch comparisons and early clean checkpoints

| Condition | Outcome | Successes | Rate |
| --- | --- | ---: | ---: |
| Matched SIGReg (wood) | [JSON](results/diffepi_3epoch_ladder/sigreg_both_matched-epoch03-250.json) | 153/250 | 61.2% |
| Difference Epi, β_d = 0.1 (wood) | [JSON](results/diffepi_3epoch_ladder/wood-beta-0p1.json) | 6/250 | 2.4% |
| Difference Epi, β_d = 1 (wood) | [JSON](results/diffepi_3epoch_ladder/sigreg_diffepi_wood_beta_1p0-epoch03-250.json) | 65/250 | 26.0% |
| Difference Epi, β_d = 10 (wood) | [JSON](results/diffepi_3epoch_ladder/sigreg_diffepi_wood_beta_10p0-epoch03-250.json) | 40/250 | 16.0% |
| Difference Epi, β_d = 50 (wood) | [JSON](results/diffepi_3epoch_ladder/sigreg_diffepi_wood_beta_50p0-epoch03-250.json) | 70/250 | 28.0% |
| Clean difference observer, β_d = 50 | [JSON](results/diffepi_3epoch_ladder/sigreg_diffepi_clean_observer_beta_50-epoch03-250.json) | 71/250 | 28.4% |
| Hybrid: β_d = 50 plus 0.1× difference SIGReg | [JSON](results/diffepi_3epoch_ladder/hybrid_diff_beta50-epoch03-250.json) | 24/250 | 9.6% |
| Difference Epi, clean training and planning (epoch 2) | [JSON](results/diffepi_3epoch_ladder/clean-diff-epi-epoch2.json) | 198/250 | 79.2% |
| Difference Epi, clean training and planning (epoch 3) | [JSON](results/diffepi_3epoch_ladder/clean-diff-epi-epoch3.json) | 207/250 | 82.8% |

### Frame diagnostics

The probe uses 90 fitting episodes and 30 disjoint validation episodes. These episodes may overlap world-model training. The rollout uses 200 validation clips. The crop swap uses 1,408 foreground-fixed frames. Both MSE values in each cell use the same variance normalization.

| Diagnostic | Diff-Epi (10/250) | Historical SIGReg (188/250) |
| --- | ---: | ---: |
| Agent position probe R² (x / y) | -0.953 / -0.833 | 0.962 / 0.964 |
| Block position probe R² (x / y) | -0.765 / -1.667 | 0.783 / 0.750 |
| Five-step variance-normalized MSE (persistence) | 0.1019 (0.0955) | 0.0143 (0.2916) |
| Wood-crop swap cosine | 0.080 | 0.257 |

The complete metrics are in [frame-diagnostics.json](results/diagnostics/frame-diagnostics.json). The [epoch-3 geometry audit](results/diagnostics/difference-embedding-geometry.json) records per-coordinate standard deviations, effective rank, and pairwise cosine on shared wood batches.

## Reproduction

Use [src/train.py](src/train.py) to launch a training configuration and [src/eval_cem.py](src/eval_cem.py) to evaluate a checkpoint.

Set up CUDA, the pinned MotionJEPA checkout, and the PushT dataset using [the reproduction guide](docs/reproduce.md). From the upstream checkout, with `REPO_ROOT` and the data paths set as described there:

```bash
python "$REPO_ROOT/src/train.py" --config "$REPO_ROOT/configs/wood-diff-epi.yaml"

PUSHT_CHECKPOINT="$STABLEWM_HOME/path/to/weights.pt" \
PUSHT_EVAL_OUTPUT="$STABLEWM_HOME/eval-wood-epi" \
PUSHT_BACKGROUND=wood EPOCH=10 python "$REPO_ROOT/src/eval_cem.py"
```

Use the export's weights.pt and adjacent config.json for evaluation. The guide lists the inputs for the state probes, rollout, wood swap, and embedding geometry scripts. Run `python results/build_tables.py --check` from this repository to verify the planning tables against the JSONs.

## License

The code in this repository is available under the [MIT License](LICENSE). The upstream MotionJEPA checkout and PushT dataset retain their own terms.
