# Predicting Corporate Bankruptcy from Financial Ratios

Can a company's financial ratios warn investors that it is heading toward bankruptcy? This project tests five classification models on about **6,800 companies** and finds that tree-based models can flag distressed firms with an **AUC of about 0.95**.

*Team project for INFO 4300 Predictive Analytics, University of Denver (November 2025), by Meenakshi Rajeev, Jessie Lee and Mahee Kulkarni.*

## Results

| Model | Accuracy | F1 | AUC | Accuracy on non-bankrupt | Accuracy on bankrupt |
|---|---:|---:|---:|---:|---:|
| **Boosted model** | **0.879** | **0.879** | 0.950 | 0.866 | 0.892 |
| **Random forest** | 0.871 | 0.872 | **0.951** | 0.851 | 0.892 |
| Decision tree | 0.833 | 0.843 | 0.903 | 0.761 | 0.908 |
| Logistic regression | 0.826 | 0.835 | 0.827 | 0.761 | 0.892 |
| Stepwise logistic regression | 0.773 | 0.786 | 0.863 | 0.702 | 0.846 |

*Scores are on a held-out validation set (70/30 split).*

**What predicts bankruptcy.** Both top models agreed on the same warning signs:
- **High leverage, weak equity:** high total debt to net worth, low equity to liability.
- **Weak or shrinking profit:** low net profit before tax per share, low total income to total expense.
- **Negative net value growth:** one of the single strongest predictors.
- **Irregular income:** large non-industry income or expenses relative to revenue.
- **Liquidity stress:** low quick ratio and current ratio.

The random forest also had nearly equal error rates for bankrupt and healthy firms. That matters here, because missing a firm that is about to fail is the expensive mistake.

## Python rebuild: testing on realistic data

The scores above were measured on a balanced validation sample. In reality only about 3% of companies go bankrupt, so I rebuilt the project in Python (`python/bankruptcy_prediction.ipynb`) and tested the models on an **untouched, imbalanced test set**, with oversampling applied only to the training data.

| Model | ROC AUC | PR AUC | 5-fold CV ROC AUC |
|---|---:|---:|---:|
| Random forest | **0.954** | 0.460 | **0.944** (+/- 0.018) |
| Gradient boosting | 0.946 | **0.479** | 0.937 (+/- 0.018) |
| Logistic regression | 0.881 | 0.298 | 0.897 (+/- 0.033) |

- **The result holds up.** Tree-based models still rank bankrupt firms far above healthy ones on realistic data, and cross-validation shows the scores are stable rather than one lucky split.
- **PR AUC tells the harder truth.** Random guessing would score 0.03, so 0.46 to 0.48 is a large improvement, but it also shows that any screen will flag some healthy firms.
- **The cut-off is a business decision.** At the default 0.5 cut-off the random forest catches 23 of 66 bankruptcies. Lowering it to 0.2 catches 45 of 66 (68%) while flagging 145 of 2,046 firms, a watch list about 7% the size of the portfolio.

![ROC and precision-recall curves](output/roc_pr_curves.png)
![Top ratios](output/top_features.png)

## Approach

1. **Data.** The [Taiwanese Bankruptcy Prediction dataset](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction) (also on Kaggle) covers 6,819 Taiwanese companies with 95 financial ratios. We removed highly correlated ratios to reduce multicollinearity, keeping 80.
2. **Class imbalance.** Only about 3% of firms went bankrupt, so a naive model could score 97% by never predicting bankruptcy. We oversampled to a balanced 240/240 sample so the models learned the patterns of failing firms.
3. **Outliers kept on purpose.** Extreme debt or negative income values are usually real signs of distress, not data errors.
4. **Models.** We built logistic, stepwise logistic, decision tree, boosted and random forest models in Alteryx, then compared them on a validation set.

## Beyond classification

- **Risk tiers with K-means clustering.** The statistics favored 2 clusters, which just separates "healthy" from "distressed." We chose 3 clusters (low, medium and high risk) so investors can spot firms in early decline. Choosing 3 cost only a little statistical fit.
- **What drives operating profit.** A stepwise regression kept 42 ratios and explained about 97% of the variation in operating profit rate (adjusted R-squared 0.973). Working capital turnover, gross margin, cash flow to sales and non-operating expenses were the strongest drivers.

## Limitations

- **The balanced sample may overstate real-world performance.** In practice bankruptcies are rare, so a deployed model would need to be checked on naturally imbalanced data.
- **No industry or economic factors.** Recessions and sector downturns drive many bankruptcies, and those aren't captured.
- **Each company is a single snapshot.** Trends over time, such as slowly worsening liquidity, would likely give earlier warnings.

## Files

| File | What it is |
|---|---|
| `report/Bankruptcy_Prediction_Report.pdf` | Full project report with model output, charts and data dictionary |
| `alteryx/bankruptcy_logistic_regression.yxmd` | Alteryx workflow: data input, 70/30 sampling, logistic regression and exploratory analysis |
| `python/bankruptcy_prediction.ipynb` | Python rebuild evaluated on the real, imbalanced test set |
| `data/data.csv` | Dataset from the UCI Machine Learning Repository |
| `output/` | Charts from the Python notebook |

## Run the Python version

```bash
pip install -r requirements.txt
cd python
jupyter notebook bankruptcy_prediction.ipynb
```

## Tools

- **Alteryx Predictive Tools:** logistic regression, decision tree, boosted model, forest model, linear and stepwise regression.
- **Python:** pandas, scikit-learn, matplotlib.
- **K-means clustering.**

## Data source

Liang, D., Lu, C.-C., Tsai, C.-F., and Shih, G.-A. (2016). Taiwanese Bankruptcy Prediction [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5004D
