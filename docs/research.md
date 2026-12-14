# Research Background

The repository's own write-up is the paper in `paper/` (`TrainPilot-Young2026.pdf`, source `main.tex`). It describes a rule-based router between the Apple Neural Engine (ANE) and the CPU for neural-network training jobs.

## The problem

Training pipelines are usually configured for one backend. On a machine that offers both an ANE (reached here through the separate `ane_trainer` package) and a CPU, which one is faster depends on the model: the code assumes convolutional models are faster on the ANE, recurrent ones on the CPU, and dense ones slightly faster on the ANE.

## What the code does about it

`HardwareOrchestrator` applies five fixed rules to a model profile and a hardware state (whether `ane_trainer` imports, the CPU load) and picks `ane` or `cpu`. `predict_performance()` returns a time from a formula whose multipliers (0.4, 0.8, 1.8) are constants written in the code. Neither the rules nor those constants were fitted to data or checked against timed training runs.

## What was and was not measured

- The paper's earlier version reported an average speedup of 24.5% over random selection. That figure does not come from timed runs. The only speedup computation in the repository is in `tests/test_integration.py` (`TestSpeedupCalculationAC22`), and it divides two outputs of the formula. The paper has been corrected (see its "Correction (December 2026)" section).
- No comparison of timed training on the ANE and the CPU, and no comparison against random selection, is recorded in the repository.
- The agent does not learn: there is no reinforcement learning, no performance log and no feedback loop.

## Not claimed

The repository does not show that the rules route well on real hardware, and it does not name any other paper that it implements.
