# TrainPilot

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10 or later">
  <a href="https://automate-capture.github.io/train-pilot/"><img src="https://img.shields.io/badge/docs-site-blue.svg" alt="Documentation"></a>
</p>

TrainPilot is a small rule-based agent that chooses, for a described neural-network training job, whether to run it on the Apple Neural Engine (`ane`) or on the CPU (`cpu`).

**Status:** an experimental implementation, run from a clone of the repository. The two choices are not yet two different kinds of hardware: both backends train the same small network on the CPU, and the `ane` one only differs in that it calls the `ane_trainer` package, which itself falls back to the CPU. The routing rules and predicted times are fixed numbers written in the code; no timed run on real hardware is recorded in the repository.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/decision-dark.svg">
    <img src="docs/assets/figures/decision-light.svg" alt="One run of TrainPilot for the small_cnn model: profile_workload looks up a fixed profile, the hardware state records whether ane_trainer can be imported and how busy the CPU is, think applies a short list of rules and picks the ane backend, and act calls TrainingEnvironment, which trains a small network for one epoch on the CPU." width="792">
  </picture>
</p>

The agent follows an observe, think, act loop in `hardware_orchestrator.py`. It **profiles** the job: `profile_workload()` returns a profile for one of three named models (`small_cnn`, `large_dense`, `sequential_model`) from a fixed table, or a rough one computed from the config you pass. It **observes** the hardware: the command line (`get_hardware_state()` in `train_orchestrated.py`) records whether the `ane_trainer` package can be imported, which it treats as "the ANE is available", and the CPU load read with `psutil`. It does not query the machine for a Neural Engine. It **thinks**: `select_backend()` applies five rules in order and returns a backend with a confidence. It **acts**: `TrainingEnvironment.execute_training()` trains a 784-128-10 network on your arrays for one epoch (batches of 32, SGD at 0.01), whatever model you named.

## Try it

Run it from a clone. The repository's `pyproject.toml` lists no dependencies and the two modules sit at the top level of the repository, so there is nothing to install for the agent itself (`hardware_orchestrator.py` uses only the standard library). The command line also needs NumPy, PyTorch and `psutil`; the `ane` backend needs the [`ane_trainer`](https://github.com/Automate-Capture/ane-trainer) package as well.

```bash
git clone https://github.com/Automate-Capture/train-pilot.git
cd train-pilot
pip install numpy torch psutil
python train_orchestrated.py --model small_cnn --dataset ./test_data_setup
```

`--model` is one of `small_cnn`, `large_dense`, `sequential_model`. `--dataset` is a folder with `X_train.npy` and `y_train.npy`; `test_data_setup/` in the repository holds a 100-sample set (shape `(100, 28, 28)`). The program logs the profile, the hardware state, the chosen backend, the predicted times and the result, and exits 0 on success and 1 on failure. A run on a machine without `ane_trainer` logs `ANE available: False` and `Selected backend: cpu`.

To use the agent directly:

```python
import time

import numpy as np

from hardware_orchestrator import HardwareOrchestrator
from train_orchestrated import TrainingEnvironment

model_config = {"name": "small_cnn", "layers": 3, "has_conv": True, "has_rnn": False}
X_train = np.random.rand(100, 28, 28)
y_train = np.random.randint(0, 10, 100)

agent = HardwareOrchestrator()
environment = TrainingEnvironment(X_train, y_train, model_config)

profile = agent.profile_workload(model_config, 100)
hw_state = {"ane_available": False, "cpu_utilization": 0.3, "timestamp": time.time()}
agent.observe(hw_state, profile)
backend = agent.think()                      # "cpu": the first rule sends everything to the CPU when the ANE is unavailable

result = agent.act(backend, environment)     # trains one epoch (needs NumPy and PyTorch)
print(result["message"])                     # "Training completed on CPU in N.NNs"

# With ane_available True the same profile selects the ane backend (confidence 0.85):
print(agent.select_backend(profile, {"ane_available": True, "cpu_utilization": 0.3}))
print(agent.predict_performance(profile, "ane"), agent.predict_performance(profile, "cpu"))
```

## The rules and the predicted times

`select_backend()` returns the first rule that matches:

| Order | Condition | Backend | Confidence |
|---|---|---|---|
| 1 | `ane_available` is false | cpu | 1.0 |
| 2 | model has a recurrent part | cpu | 0.95 |
| 3 | model has convolutions and CPU use is below 0.5 | ane | 0.85 |
| 4 | no convolutions, not recurrent, CPU use below 0.3 | ane | 0.7 |
| 5 | anything else | cpu | 0.8 |

`predict_performance()` is a formula, not a measurement: a base time of `(log2(params) + layers) / 10` seconds, multiplied by 1.8 for a recurrent model on `ane`, 0.4 for a convolutional model on `ane`, 0.8 for any other model on `ane`, and 1.0 on `cpu`. For `small_cnn` that gives 0.74 s on `ane` and 1.86 s on `cpu`.

## What is and is not measured

The project's paper (`paper/TrainPilot-Young2026.pdf`, source `paper/main.tex`) reported an average speedup of 24.5% over random backend selection; the corrected paper no longer does. In the repository that figure came from the formula above: `tests/test_integration.py` (`TestSpeedupCalculationAC22`) computes the speedup from `predict_performance()` for both backends. It is not a comparison of timed training runs, and no results file is recorded. The tests in `tests/` check the profile, the rules and the formula; run them with `pip install pytest` and `pytest tests/`.

The test suite has 272 tests; 266 pass and 6 fail (run on 14 December 2026). The 6 are in `tests/test_predict_performance.py` and expect other constants for a model with no convolutions and no recurrent part (1.0 on `ane`, 0.95 on `cpu`) than the formula above uses (0.8 and 1.0). Nobody has decided which is right, so the README follows the code.

## API Reference

### `HardwareOrchestrator`
Core decision-making agent for backend selection.

**Constructor:**
- `__init__()`: Initialize orchestrator with empty observation state.

**Methods:**
- `profile_workload(model_config: dict, dataset_size: int) -> dict`: Extracts workload characteristics. Returns dict with keys: `params`, `layers`, `has_conv`, `has_rnn`, `depth`, `avg_layer_size`.
  ```python
  model_config = {"name": "small_cnn", "layers": 3, "has_conv": True, "has_rnn": False}
  profile = orchestrator.profile_workload(model_config, dataset_size=10000)
  # {'params': 50000, 'layers': 3, 'has_conv': True, 'has_rnn': False, 'depth': 5, 'avg_layer_size': 1000}
  ```

- `observe(hardware_state: dict, workload_profile: dict) -> None`: Store current observation (called before `think()`).
  ```python
  hw_state = {"ane_available": True, "cpu_utilization": 0.3, "timestamp": time.time()}
  orchestrator.observe(hw_state, profile)
  ```

- `think() -> str`: Decide backend ("ane" or "cpu") based on last observation.
  ```python
  backend = orchestrator.think()  # Returns "ane" or "cpu"
  ```

- `predict_performance(profile: dict, backend: str) -> float`: Estimate training time (seconds).
  ```python
  ane_time = orchestrator.predict_performance(profile, "ane")
  cpu_time = orchestrator.predict_performance(profile, "cpu")
  ```

- `select_backend(profile: dict, hardware_state: dict) -> tuple`: Returns `(backend: str, confidence: float)` using deterministic rules.
  ```python
  backend, confidence = orchestrator.select_backend(profile, hw_state)
  # ("cpu", 0.8) or ("ane", 0.85)
  ```

- `act(action: str, environment) -> dict`: Execute training on selected backend. Returns dict with keys: `status`, `backend`, `execution_time`, `message`.
  ```python
  result = orchestrator.act("cpu", training_environment)
  # {'status': 'success', 'backend': 'cpu', 'execution_time': 2.34, 'message': '...'}
  ```

### `TrainingEnvironment`
Manages training execution on ANE or CPU backends.

**Constructor:**
- `__init__(X_train: np.ndarray, y_train: np.ndarray, model_config: dict)`: Initialize with training data and model configuration.

**Methods:**
- `execute_training(backend: str, workload_profile: dict) -> dict`: Execute training on specified backend. Returns dict with keys: `status`, `backend`, `execution_time`, `message`.

## Background

The repository's own write-up is the paper named above; the [research page](https://automate-capture.github.io/train-pilot/research/) has a longer discussion. The repository does not name any other paper that it implements.

This is one of the organisation's experimental implementations. Published code alone does not establish independent reproduction or production readiness.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
