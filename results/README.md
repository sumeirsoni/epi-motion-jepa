# Result files

Each planning JSON has the ordered 250-start panel and a Boolean outcome per start. `rows`, `episodes`, `start_steps` and `reset_seeds` identify the task. The goal offset, action normalization and planner fields describe its evaluation. The checkpoint SHA-256 identifies the weights behind a result. Some historical artifacts lack action normalization metadata.

| File | Condition |
| --- | --- |
| `wood-sigreg.json` | Matched-wrapper SIGReg on both branches, epoch 10 |
| `wood-sigreg-historical.json` | Re-evaluation of the earlier native SIGReg checkpoint, epoch 10 (188/250) |
| `wood-diff-epi.json` | Frame SIGReg plus difference Epi, epoch 10 |
| `wood-frame-epi.json` | Frame Epi (wood observer) plus difference SIGReg, epoch 10 |
| `wood-full-epi.json` | Epi on both branches, epoch 10 |
| `wood-clean-frame-observer.json` | Frame Epi (clean observer) plus difference SIGReg, epoch 10. Wood for model training and planning |
| `clean-diff-epi-epoch2.json`, `clean-diff-epi-epoch3.json` | Frame SIGReg plus difference Epi, clean training and evaluation |

`frame-diagnostics.json` records the absolute-state linear probe, open-loop frame-predictor errors at 1, 5 and 10 steps, and the wood-swap check. The probes split by episode (90 train, 30 validation). These are episode-disjoint **probe** splits. The SIGReg comparator in these diagnostics is the historical 188/250 checkpoint.

`difference-geometry.json` records the difference embedding statistics on fixed batches for the Diff-Epi epochs 2 and 10 and the historical SIGReg checkpoint.

`sigreg-wrapper-parity.json` records the native versus wrapped SIGReg comparison on a shared batch, including loss terms, gradients, and optimizer state updates.
