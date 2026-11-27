# Abandoned 150-image matrix attempt

This note records an incomplete exploratory attempt to run all 12 seed/partition combinations at 20 rounds. I stopped it after observing that one paired run took several minutes per model and the full plan would require substantially more CPU time.

The focused three-seed `dirichlet_alpha_0.5` study is stored in [`../expanded-budget-150-alpha05/`](../expanded-budget-150-alpha05/). The partial run files were archived outside the final repository.

## Measured continuation attempt (November 22, 2026)

I resumed the missing IID, `alpha=1.0`, and dominant-farm runs using the same 150/20/20-per-class protocol and 20-round budget. The first IID FedAvg model reached 20 rounds after about 12 minutes. I interrupted the paired job while FedProx was still incomplete. The remaining nine pairs would take several hours on this CPU at the observed rate. The final summaries use the completed three-seed study.
