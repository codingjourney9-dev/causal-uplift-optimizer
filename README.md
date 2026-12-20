# Causal Uplift Modeling & Promo Budget Optimizer

Causal inference pipeline that targets users who convert *because* of a promotion (Persuadables) rather than users who would convert anyway (Sure Things).

## Results (Hillstrom 64k Dataset, Top 20% Budget)

| Model | Qini | AUUC | Net Profit | ROI |
| :--- | :---: | :---: | :---: | :---: |
| Propensity (Baseline) | 0.0139 | 0.0212 | $2,942.75 | 76.6% |
| S-Learner | 0.0259 | 0.0220 | $2,777.60 | 72.3% |
| T-Learner | 0.0211 | 0.0217 | $2,462.03 | 64.1% |
| **X-Learner** | **0.0326** | **0.0224** | **$3,423.46** | **89.2%** |

## Features
- **Meta-Learners:** S-Learner, T-Learner, and X-Learner with LightGBM backbones vs. standard Propensity baseline.
- **Causal Evaluation:** Qini Coefficient, AUUC, and decile-level observed uplift.
- **Budget Simulator:** Interactive ROI & net profit simulation under constrained promo budgets.
- **Segmentation:** Classifies users into Persuadables, Sure Things, Lost Causes, and Sleeping Dogs.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py