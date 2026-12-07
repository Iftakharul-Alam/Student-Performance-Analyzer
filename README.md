# Student Performance Analyzer

Interactive Python/Streamlit educational data analytics toolkit.

## Installation

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the localhost URL displayed by Streamlit (usually http://localhost:8501).

## Features

- Upload CSV or XLSX, or use a generated synthetic sample dataset.
- Map identifier, group, score, attendance and study-hours columns.
- Configure passing and support-review thresholds.
- View descriptive statistics, missingness, duplicates, distributions, group comparisons, correlations and individual records.
- Train an optional experimental random forest score model with a holdout evaluation.
- Export analyzed CSV and JSON summary.

## Expected data

A table with one row per student (or student record) and one or more numeric score columns. Optional columns include `student_id`, `class`, `attendance`, and `study_hours`. Scores and attendance should use a 0–100 scale. Use the sidebar to map columns.

## Limitations and privacy

- This is a demonstration analytics application, not a validated educational assessment tool.
- The model is not appropriate for admissions, grading, or other consequential decisions.
- A review flag is not a diagnosis of a student.
- Treat uploaded education records as confidential. Running Streamlit on a public server requires appropriate authentication, access controls and data governance.
- The frontend mockup is aspirational; the actual app uses Streamlit's standard UI.

## License

MIT. See LICENSE.
