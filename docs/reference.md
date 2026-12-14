# API Reference

Both classes are imported from the top level of a clone: `from hardware_orchestrator import HardwareOrchestrator` and `from train_orchestrated import TrainingEnvironment`.

## `HardwareOrchestrator` (`hardware_orchestrator.py`)

```python
class HardwareOrchestrator:
    def __init__(self): ...
    def profile_workload(self, model_config: dict, dataset_size: int) -> dict: ...
    def observe(self, hardware_state: dict, workload_profile: dict) -> None: ...
    def think(self) -> str: ...
    def predict_performance(self, profile: dict, backend: str) -> float: ...
    def select_backend(self, profile: dict, hardware_state: dict) -> tuple: ...
    def act(self, action: str, environment) -> dict: ...
```

- **`profile_workload(model_config, dataset_size)`**: returns a dict with `params`, `layers`, `has_conv`, `has_rnn`, `depth`, `avg_layer_size`. `model_config` has `name`, `layers`, `has_conv`, `has_rnn`. A name of `small_cnn`, `large_dense` or `sequential_model` is looked up in a fixed table; other names are profiled roughly from the config. `dataset_size` is not used.

  ```python
  profile = agent.profile_workload({"name": "small_cnn", "layers": 3, "has_conv": True, "has_rnn": False}, 10000)
  # {'params': 50000, 'layers': 3, 'has_conv': True, 'has_rnn': False, 'depth': 5, 'avg_layer_size': 1000}
  ```

- **`observe(hardware_state, workload_profile)`**: stores them for `think()`. `hardware_state` has `ane_available`, `cpu_utilization` and `timestamp`.
- **`think()`**: returns `"ane"` or `"cpu"` from the stored observation, `"cpu"` if there is none.
- **`select_backend(profile, hardware_state)`**: returns `(backend, confidence)` from five rules in order; the rules are listed in [Architecture](architecture.md).

  ```python
  agent.select_backend(profile, {"ane_available": True, "cpu_utilization": 0.3})   # ('ane', 0.85)
  ```

- **`predict_performance(profile, backend)`**: a time in seconds from a fixed formula, not a measurement. It does not use the hardware load or the dataset size.
- **`act(action, environment)`**: calls `environment.execute_training(backend=action, workload_profile=...)` and returns its dict (`status`, `backend`, `execution_time`, `message`), or a failure dict if it raises.

## `TrainingEnvironment` (`train_orchestrated.py`)

- **`TrainingEnvironment(X_train, y_train, model_config)`**: holds the arrays and the config. It needs NumPy and PyTorch when it trains.
- **`execute_training(backend, workload_profile) -> dict`**: trains a 784-128-10 network for one epoch (batches of 32, SGD at 0.01) and returns `status`, `backend`, `execution_time`, `message`. The `ane` backend calls the `ane_trainer` package, which falls back to the CPU.

## Command line

```bash
python train_orchestrated.py --model {small_cnn|large_dense|sequential_model} --dataset <folder with X_train.npy and y_train.npy>
```

Exit code 0 on success, 1 on failure.
