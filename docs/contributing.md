# Contributing

Contributions are welcome.

## Development Setup

```bash
git clone https://github.com/Automate-Capture/train-pilot.git
cd train-pilot
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest tests/
```

Of the 272 tests, 266 pass and 6 fail (run on 14 December 2026). The 6 are in `tests/test_predict_performance.py`: they expect other constants for a model with no convolutions and no recurrent part (1.0 on `ane` and 0.95 on `cpu`) than `predict_performance()` uses (0.8 and 1.0). This page and the README describe the code.

## Code Style

- Follow PEP 8 conventions
- Add type hints to all function signatures
- Write docstrings (Google style) for public functions
- Include unit tests for new functionality

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes with tests
4. Run the test suite: `pytest tests/`
5. Commit with a descriptive message
6. Push and open a Pull Request

## Reporting Issues

Please include:
- Description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Python version and OS
