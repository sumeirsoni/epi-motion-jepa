# PushT planning outcomes

## Ten-epoch runs

| Condition | Outcome | Successes | Rate |
| --- | --- | ---: | ---: |
| Historical SIGReg baseline (wood) | [JSON](main_250start/wood-sigreg-historical.json) | 188/250 | 75.2% |
| Matched SIGReg baseline (wood) | [JSON](main_250start/wood-sigreg.json) | 187/250 | 74.8% |
| Difference Epi, β_d = 0.1 (wood) | [JSON](main_250start/wood-diff-epi.json) | 10/250 | 4.0% |
| Frame Epi, wood observer | [JSON](main_250start/wood-frame-epi.json) | 8/250 | 3.2% |
| Epi on both branches (wood) | [JSON](main_250start/wood-full-epi.json) | 6/250 | 2.4% |
| Frame Epi, clean observer and wood encoder | [JSON](main_250start/wood-clean-frame-observer.json) | 196/250 | 78.4% |
| Frame Epi, clean training and planning | [JSON](main_250start/clean-frame-epi-epoch10.json) | 211/250 | 84.4% |
| Difference Epi, clean training and planning | [JSON](main_250start/clean-diff-epi-epoch10.json) | 230/250 | 92.0% |

## Epoch-2 observer switch

| Condition | Outcome | Successes | Rate |
| --- | --- | ---: | ---: |
| Starting checkpoint (epoch 2) | [JSON](epoch2_replay/wood-frame-epi-epoch2.json) | 112/250 | 44.8% |
| Same wood crop as encoder (epoch 3) | [JSON](epoch2_replay/baseline-control-replay-250.json) | 33/250 | 13.2% |
| Independent wood crop (epoch 3) | [JSON](epoch2_replay/baseline-independent-replay-250.json) | 5/250 | 2.0% |
| Clean frame observer (epoch 3) | [JSON](epoch2_replay/eval-clean_observer-250.json) | 9/250 | 3.6% |

## Three-epoch comparisons and early clean checkpoints

| Condition | Outcome | Successes | Rate |
| --- | --- | ---: | ---: |
| Matched SIGReg (wood) | [JSON](diffepi_3epoch_ladder/sigreg_both_matched-epoch03-250.json) | 153/250 | 61.2% |
| Difference Epi, β_d = 0.1 (wood) | [JSON](diffepi_3epoch_ladder/wood-beta-0p1.json) | 6/250 | 2.4% |
| Difference Epi, β_d = 1 (wood) | [JSON](diffepi_3epoch_ladder/sigreg_diffepi_wood_beta_1p0-epoch03-250.json) | 65/250 | 26.0% |
| Difference Epi, β_d = 10 (wood) | [JSON](diffepi_3epoch_ladder/sigreg_diffepi_wood_beta_10p0-epoch03-250.json) | 40/250 | 16.0% |
| Difference Epi, β_d = 50 (wood) | [JSON](diffepi_3epoch_ladder/sigreg_diffepi_wood_beta_50p0-epoch03-250.json) | 70/250 | 28.0% |
| Clean difference observer, β_d = 50 | [JSON](diffepi_3epoch_ladder/sigreg_diffepi_clean_observer_beta_50-epoch03-250.json) | 71/250 | 28.4% |
| Hybrid: β_d = 50 plus 0.1× difference SIGReg | [JSON](diffepi_3epoch_ladder/hybrid_diff_beta50-epoch03-250.json) | 24/250 | 9.6% |
| Difference Epi, clean training and planning (epoch 2) | [JSON](diffepi_3epoch_ladder/clean-diff-epi-epoch2.json) | 198/250 | 79.2% |
| Difference Epi, clean training and planning (epoch 3) | [JSON](diffepi_3epoch_ladder/clean-diff-epi-epoch3.json) | 207/250 | 82.8% |
