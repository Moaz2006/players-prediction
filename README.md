# FIFA Player Market Value Prediction

A machine learning project that predicts a football player's market value (in euros) from their attributes, using regression models.

## Goal
Estimate a player's market value from age, ratings, potential, position and skill scores.

## Dataset
Dataset: 17,954 players, 51 columns. After cleaning: 15,675 outfield players, 20 columns.

## Workflow
1. Data cleaning: dropped columns that do not affect value (names, birth date, body type, preferred foot, national team info, release clause) and removed rows with no value.
2. Feature engineering: grouped the detailed skills into four scores (attacking, playmaking, athletic, defending), added age groups and growth potential, and one-hot encoded positions.
3. Target: the log of the player's value (`log_value_euro`), because values are heavily skewed.
4. Leakage prevention: the raw value and its log are removed from the features.
5. Modeling: Linear Regression, Ridge and Random Forest, evaluated on a held-out test set.

## Results
Results are the same with and without `wage_euro`.

| Model | R2 train | R2 test |
|---|---|---|
| Linear Regression | 0.9814 | 0.9807 |
| Ridge | 0.9814 | 0.9808 |
| Random Forest | 0.9995 | 0.9968 |

Typical prediction error (Random Forest): about 4.1% (MAE on the log scale = 0.0400).

Linear Regression and Ridge are almost identical, so regularization added little. Random Forest performed best on the test set.

## Feature importance (Random Forest)
`overall_rating` is by far the strongest predictor (about 0.90), followed by `potential` (about 0.06) and `age` (about 0.02).

This shows the high R² mostly reflects how closely FIFA's market value follows `overall_rating`, so it measures this dataset's valuation, not the real market.

## Two versions of the experiment
- Main notebook: includes `wage_euro` as a feature.
- `players-prediction-no-wage.ipynb`: removes `wage_euro`, to check that the model does not depend on wage.

## How to run
1. Put `fifa_players.csv` next to the notebook.
2. pip install numpy pandas matplotlib seaborn scikit-learn
3. Open a notebook and run all cells.

## Limitations and next steps
- Single train/test split, no cross-validation yet.
- The target is very close to `overall_rating`, so a lower R² is expected on real-world data.
- Not done yet: a run without `overall_rating` and `potential`, a small demo app.

## Files
- The two notebooks above
- `fifa_players.csv`

## Tools
Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn.
