# Result files

[Planning tables](summary_tables.md) are generated from the Boolean success outcomes. Run `python results/build_tables.py --check` to check both copies of the tables.

Each planning file records its ordered outcomes. Panel and checkpoint fields identify the evaluation where they were recorded. Historical files can lack some normalization metadata.

- main_250start contains final ten-epoch runs. Historical SIGReg and the matched wrapper are separate checkpoints.
- epoch2_replay contains evaluations after resuming from the epoch-2 boundary and training through epoch 3.
- diffepi_3epoch_ladder includes the matched epoch-3 SIGReg baseline, wood beta sweep, clean difference observer, hybrid, and early clean checkpoints.
- diagnostics contains probes, rollouts, foreground-fixed wood swaps, embedding geometry, and the matched wrapper parity audit.
