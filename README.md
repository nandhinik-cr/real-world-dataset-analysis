# Week 2 — Real-World Dataset Analysis

This project analyzes the real-world Titanic passenger dataset with Python, Pandas, NumPy, and Matplotlib. It follows the Week 2 task requirements: import, clean, explore, handle missing values and duplicates, filter, sort, group, aggregate, analyze relationships, visualize, and summarize.

## Files

- `week2_titanic_analysis.ipynb` — Colab-ready notebook with explanations, code, visualizations, and written findings.
- `week2_titanic_analysis.py` — reusable local/Python script with the same analysis.
- `requirements.txt` — Python dependencies.
- `outputs/` — generated PNG visualizations when the script is run.

## Run in Google Colab

1. Upload `week2_titanic_analysis.ipynb` to Google Colab.
2. Open the notebook and run all cells in order.
3. The notebook downloads the Titanic CSV from a public raw-data URL, so no local file is needed.
4. Save a copy in your Google Drive or GitHub repository.

## Run locally

```bash
pip install -r requirements.txt
python week2_titanic_analysis.py
```

## Dataset

The dataset contains passenger records from the Titanic. It includes survival status, sex, age, passenger class, fare, family relationships, embarkation location, and other variables. The source is the public Seaborn Titanic dataset:

`https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv`

## Analysis questions

- What factors are associated with survival?
- Did survival differ by passenger class and sex?
- How did age and fare relate to survival?
- Did traveling alone affect survival?
- Which variables had the strongest numerical relationship with survival?

## Submission

Create a GitHub repository containing this project, commit all notebook/script/README files, and submit the repository URL on the dashboard. Create a LinkedIn post describing your project, key findings, tools used, and repository link, then submit the LinkedIn post URL on the dashboard.
