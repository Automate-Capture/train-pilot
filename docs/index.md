# TrainPilot

TrainPilot is a small rule-based agent that chooses, for a described neural-network training job, whether to run it on the Apple Neural Engine (`ane`) or on the CPU (`cpu`).

!!! note "Status"
    An experimental implementation, run from a clone of the repository. Both backends train the same small network on the CPU; the `ane` one only differs in that it calls the `ane_trainer` package, which itself falls back to the CPU. The routing rules and predicted times are fixed numbers written in the code. No timed run on real hardware is recorded in the repository.

## What it does

- **Profiles** the job: `profile_workload()` returns a profile for one of three named models (`small_cnn`, `large_dense`, `sequential_model`) from a fixed table, or a rough one computed from the config you pass.
- **Observes** the hardware: `train_orchestrated.py` records whether the `ane_trainer` package can be imported (treated as "the ANE is available") and the CPU load read with `psutil`. It does not query the machine for a Neural Engine.
- **Thinks**: `select_backend()` applies five rules in order and returns a backend with a confidence.
- **Acts**: `TrainingEnvironment.execute_training()` trains a 784-128-10 network on your arrays for one epoch, whatever model you named.

`predict_performance()` returns a time from a formula, not a measurement. See [Architecture](architecture.md) for the rules and the formula.

## Try it

Run it from a clone; see [Installation](getting-started/installation.md) and the [Quick Start](getting-started/quick-start.md).

```bash
git clone https://github.com/Automate-Capture/train-pilot.git
cd train-pilot
pip install numpy torch psutil
python train_orchestrated.py --model small_cnn --dataset ./test_data_setup
```
