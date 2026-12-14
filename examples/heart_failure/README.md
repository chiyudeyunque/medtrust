# Heart failure example

Run from the repository root:

```bash
medtrust audit --config examples/heart_failure/config.yaml --output reports/example
```

The configuration points to the bundled UCI Heart Failure Clinical Records
dataset and uses a logistic-regression model with 5-fold cross-validation.
The follow-up variable `time` is excluded to avoid leakage.
