# Installation

TrainPilot is run from a clone of the repository. The two modules, `hardware_orchestrator.py` and `train_orchestrated.py`, sit at the top level of the repository and are imported from there. The project is not published on PyPI, so `pip install train-pilot` does not install it.

```bash
git clone https://github.com/Automate-Capture/train-pilot.git
cd train-pilot
```

## Requirements

- Python 3.10 or later.
- `hardware_orchestrator.py` uses only the standard library.
- `train_orchestrated.py` (the command line and `TrainingEnvironment`) also needs NumPy, PyTorch and `psutil`:

  ```bash
  pip install numpy torch psutil
  ```

- The `ane` backend calls the [`ane_trainer`](https://github.com/Automate-Capture/ane-trainer) package. Without it, the agent reports the ANE as unavailable and chooses `cpu`.

## For development

```bash
pip install pytest
pytest tests/
```
