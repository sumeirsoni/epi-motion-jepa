# PushT world-model experiments

With a fixed wood-texture distractor in each PushT rollout, MotionJEPA solved **187 of 250 starts**. Replacing SIGReg on its difference-image branch with an epiplexity score reduced success to **10 of 250**. The two models used the same training wrapper and were evaluated on the same starts, goals, crops, reset seeds, and cross-entropy method (CEM) planner settings.

## Planning results

Each final checkpoint below came from one training run. The panel was reused during development.

| Frame regularizer | Difference regularizer | Observer input if using frame Epi | Wood success |
| --- | --- | --- | ---: |
| SIGReg | SIGReg | | **187 / 250** |
| SIGReg | Epi | | **10 / 250** |
| Epi | SIGReg | Wood frames | 8 / 250 |
| Epi | Epi | Wood frames | 6 / 250 |
| Epi | SIGReg | Clean frames | **196 / 250** |

The first two rows are the matched difference-branch comparison. The baseline solved 177 starts that the ablation missed. The reverse happened zero times. The estimated gap is 70.8 percentage points, with a paired-start bootstrap interval of 65.2–76.4 points. This interval measures variation across starts for these checkpoints. Each condition has one training seed.

The last row changes what the frame regularizer can see from the first update. The world model still trains on wood frames, and CEM still plans on wood. The frame Epi observer receives the corresponding clean frames. Initial score calibration is rerun on that input pairing.

## What failed

The difference-branch change also affected the **frame embeddings** that CEM uses. On a 90/30 episode probe split, held-out linear decoding of agent and block position fell below the mean-prediction baseline for all four coordinates. With SIGReg on both branches, validation R² was about 0.96 for agent position and 0.75–0.78 for block position. The models both struggled with orientation. Swapping only the wood crop shifted the ablation’s frame embeddings more, and its five-step predictor was worse than persistence on variance-normalized MSE.

The clean-trained difference-Epi model solved 198/250 starts at epoch 2 and 207/250 at epoch 3 with clean evaluation images. Those runs change the background during both training and evaluation. They leave open which part of the wood setup drove the difference.

## Check the result

Python 3.10+ is enough to check the published outcomes and recover the paired counts:

```bash
python3 src/compare.py results/wood-sigreg.json results/wood-diff-epi.json
```

- [Setup and run commands](docs/reproduce.md) cover the matched SIGReg and difference-Epi training runs and the audited CEM evaluator.
- [Result files](results/README.md) document the per-start data and the frozen-checkpoint diagnostics.
- [Epi score](src/epi_score.py) fits a ridge readout from a frozen random CNN to the model embeddings. The training objective rewards a large score relative to its initial value.

The planning backbone and wood augmentation come from [MotionJEPA](https://arxiv.org/abs/2609.23881) and its [official downstream code](https://github.com/vivoTechResearch/motionjepa). The Epi objective follows [EpiWM](https://the-puzzler.github.io/blog/epiwm/). The experiments use the [LeWorldModel PushT dataset](https://huggingface.co/datasets/quentinll/lewm-pusht).
