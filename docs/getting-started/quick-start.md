# Quick Start

TrainPilot chooses between the `ane` and `cpu` backends for a described training job. Run the commands below from the root of a clone (see [Installation](installation.md)).

## Command line

```bash
python train_orchestrated.py --model small_cnn --dataset ./test_data_setup
```

`--model` is one of `small_cnn`, `large_dense`, `sequential_model`. `--dataset` is a folder with `X_train.npy` and `y_train.npy`; `test_data_setup/` holds a 100-sample set of shape `(100, 28, 28)`. The program logs the profile, the hardware state, the chosen backend, the predicted times and the result, and exits 0 on success and 1 on failure. On a machine without `ane_trainer` it logs `ANE available: False` and `Selected backend: cpu`.

## From Python

The class is `HardwareOrchestrator` (there is no `ReasoningAgent` class).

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

The last line prints the formula's predicted times, 0.74 s for `ane` and 1.86 s for `cpu` for `small_cnn` (see [Architecture](../architecture.md)). They are not measured times.

## Methods

| Method | Purpose | Returns |
| :--- | :--- | :--- |
| `profile_workload(model_config, dataset_size)` | Profile from the fixed table or the config | dict |
| `observe(hardware_state, workload_profile)` | Store an observation | `None` |
| `think()` | Apply the rules to the stored observation | `"ane"` or `"cpu"` |
| `select_backend(profile, hardware_state)` | The rules themselves | `(backend, confidence)` |
| `predict_performance(profile, backend)` | Formula-based time in seconds | float |
| `act(action, environment)` | Call `environment.execute_training()` | dict |
