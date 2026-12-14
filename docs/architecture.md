# Architecture

TrainPilot is two modules at the top level of the repository. `hardware_orchestrator.py` holds `HardwareOrchestrator`, an observe, think, act loop that uses only the standard library. `train_orchestrated.py` holds the command line, `get_hardware_state()` and `TrainingEnvironment`.

```mermaid
graph TD
    A[Command line: --model, --dataset] --> B[train_orchestrated.py];
    B --> C[profile_workload];
    B --> H[get_hardware_state];
    C --> D[observe / think];
    H --> D;
    D --> E[select_backend: five rules];
    E --> F[act];
    F --> G[TrainingEnvironment.execute_training];
```

## Modules

### `hardware_orchestrator.py`

- `profile_workload(model_config, dataset_size)` returns a profile (`params`, `layers`, `has_conv`, `has_rnn`, `depth`, `avg_layer_size`). For `small_cnn`, `large_dense` and `sequential_model` the values come from a fixed table in the code, with `has_conv`, `has_rnn` and `layers` overridable from the config. Any other name gets a rough profile computed from the config.
- `observe()` stores a hardware state and a profile; `think()` applies `select_backend()` to them (and returns `cpu` if nothing was observed).
- `select_backend(profile, hardware_state)` returns the first rule that matches:

  | Order | Condition | Backend | Confidence |
  |---|---|---|---|
  | 1 | `ane_available` is false | cpu | 1.0 |
  | 2 | model has a recurrent part | cpu | 0.95 |
  | 3 | model has convolutions and CPU use is below 0.5 | ane | 0.85 |
  | 4 | no convolutions, not recurrent, CPU use below 0.3 | ane | 0.7 |
  | 5 | anything else | cpu | 0.8 |

- `predict_performance(profile, backend)` is a formula, not a measurement and not a model fitted to logs: a base time of `(log2(params) + layers) / 10` seconds, multiplied by 1.8 for a recurrent model on `ane`, 0.4 for a convolutional model on `ane`, 0.8 for any other model on `ane`, and 1.0 on `cpu`. It ignores the dataset size and the hardware load. For `small_cnn` it gives 0.74 s on `ane` and 1.86 s on `cpu`.
- `act(action, environment)` calls `environment.execute_training()` and returns its result, or a failure dict if it raises.

### `train_orchestrated.py`

- `get_hardware_state()` records whether `ane_trainer` can be imported and the CPU load from `psutil`. It does not query for a Neural Engine.
- `TrainingEnvironment.execute_training()` trains a 784-128-10 network on the arrays you give it for one epoch (batches of 32, SGD at 0.01), whatever model you named. The `ane` backend calls the `ane_trainer` package, which itself falls back to the CPU.
- `main()` runs profile, observe, think, predict and act, and exits 0 or 1.

## What is not built

- The agent keeps no performance log and learns nothing from past runs; there is no feedback loop and no reinforcement learning.
- No model's FLOPs, memory access or data loading time are computed.
- No timed training run on real hardware is recorded in the repository.

## Tests

`tests/` checks the profiles, the rules and the formula. Run `pytest tests/`. `TestSpeedupCalculationAC22` in `tests/test_integration.py` computes a speedup from `predict_performance()`, that is, from the formula above.
