# AIOralCav

Disease-specific survival analysis for the head and neck cohort.

## Run the pipeline

Use Python 3.10 or newer. Create an isolated environment and install the
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the analysis with an Excel or CSV input:

```bash
python dss_survival_pipeline.py path/to/your_data.xlsx
```

Optional arguments:

```text
--output-dir PATH  Output directory (default: outputs)
--bootstrap N      C-index bootstrap resamples (default: 500)
```

The input must include every predictor listed in
`CATEGORICAL_PREDICTORS` and `CONTINUOUS_PREDICTORS`, plus
`CGDisease_specific_survival_following_last_follow_up` as a binary event
indicator and `EFDSSTime` as numeric follow-up time. Edit these constants in
`dss_survival_pipeline.py` if the spreadsheet uses a different variable set.

Results are written to `outputs/`, including Table 1, the correlation heatmap,
Kaplan-Meier curves and pairwise log-rank tests, Coxnet coefficients, and model
performance.
