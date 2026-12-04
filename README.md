# Epi-MotionJEPA

Can you replace SIGReg in [MotionJEPA](https://arxiv.org/abs/2609.23881) with [EpiWM](https://the-puzzler.github.io/blog/epiwm/)’s epiplexity regularizer when the world has visual distractors? MotionJEPA regularizes both frame embeddings and embeddings of the difference between consecutive frames. Epi rewards the model for preserving features that a frozen CNN can pick up from its inputs.

On PushT with a fixed wood-texture background per rollout, MotionJEPA with SIGReg on both branches solved **187/250** starts. Putting Epi on the frame branch dropped success to **8/250**. Give only the frame Epi observer clean images during training, and success jumped to **196/250**, even though the world model still trained and planned on wood. That split points to what the observer was rewarding.

The obvious next move was to put Epi on the difference branch. Where the scene stays still, subtracting consecutive frames cancels out the wood. But replacing difference SIGReg with Epi at `β_d = 0.1` dropped planning success to **10/250**. A separately trained difference-Epi model reached **207/250 at epoch 3** when both training and planning used clean images.

## Planning results

| Frame regularizer | Difference regularizer | Frame Epi observer sees | Wood success |
| --- | --- | --- | ---: |
| SIGReg | SIGReg | | **187 / 250 (74.8%)** |
| SIGReg | Epi | | **10 / 250 (4.0%)** |
| Epi | SIGReg | Wood frames | 8 / 250 (3.2%) |
| Epi | Epi | Wood frames | 6 / 250 (2.4%) |
| Epi | SIGReg | Clean frames | **196 / 250 (78.4%)** |

The first two rows share the same training wrapper, starts, goals, crops, reset seeds, and cross-entropy method (CEM) planner settings. SIGReg solved 177 starts that difference Epi missed. Difference Epi won zero. The gap was **70.8 percentage points** (paired-start bootstrap 95% interval, 65.2 to 76.4 points). Each condition uses one training seed, and the panel was reused during development.

## How the difference branch changed what the planner saw

CEM scores candidate moves in the frame embedding. Changing the difference regularizer still changed what that frame embedding kept.

- **Position got harder to recover.** On a 90/30 episode split for the ridge probes, decoding the agent and T-block positions from difference-Epi frame embeddings scored below the mean-prediction baseline on all four coordinates. The historical SIGReg checkpoint scored about 0.96 R² for agent position and 0.75 to 0.78 for block position.
- **Difference Epi lost to persistence at five steps.** Its variance-normalized prediction MSE was 0.102 versus 0.096 for repeating the last observed embedding. SIGReg’s five-step error was about 20× lower than its own persistence baseline (0.014 vs. 0.292).
- **Changing the wood moved the embeddings.** With the foreground held fixed, a crop swap produced a mean relative L2 shift of 1.36 for difference Epi and 1.21 for SIGReg. Mean cosine similarity between embeddings before and after the swap was 0.08 for difference Epi and 0.26 for SIGReg.

What might explain it? Frame SIGReg encourages embeddings to spread out, and distinct wood crops can help satisfy that objective. The difference branch may help anchor the representation to motion. At the tested weight, the weighted difference-Epi gradient on fixed training batches was orders of magnitude smaller than the gradient from applying difference SIGReg to the same checkpoint and inputs. And the wood only cancels where pixels stay the same. At moving edges, the foreground covers and uncovers the texture.

The clean difference-Epi run solved 198/250 at epoch 2 and 207/250 at epoch 3. That narrows the problem to the wood setup at this weight. A weight sweep with the wood held fixed would test whether a stronger difference-Epi gradient is enough to recover planning performance.

## Reproduce and inspect

Use Python 3.10 or later to recompute the paired counts from the saved outcomes.

```bash
python3 src/compare.py results/wood-sigreg.json results/wood-diff-epi.json
```

- [Training and evaluation](docs/reproduce.md) covers the matched SIGReg and difference-Epi runs and the audited CEM evaluator.
- [Result files](results/README.md) document the per-start outcomes and checkpoint diagnostics.
- [Epiplexity score](src/epi_score.py) implements the ridge readout from frozen CNN features to model embeddings.

The experiments use the [official MotionJEPA planning code](https://github.com/vivoTechResearch/motionjepa) and the [LeWorldModel PushT dataset](https://huggingface.co/datasets/quentinll/lewm-pusht).
