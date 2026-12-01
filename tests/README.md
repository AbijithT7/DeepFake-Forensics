# Tests

Automated unit, integration, and API regression tests for DeepFake Forensics.

## Run

```bash
python -m unittest discover -s tests -v
```

For API concurrency safety checks or individual suites:

```bash
python -m unittest tests/test_api.py -v
python -m unittest tests/test_inference.py -v
```
