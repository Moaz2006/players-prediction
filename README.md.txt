# FIFA Players Market Value Prediction

Predicting football players' market value (in euros) from their ratings, age, wage, position and skill-group scores, using Python and scikit-learn.

## Results

| Model | R2 train | R2 test |
|---|---|---|
| Linear Regression | 0.9814 | 0.9807 |
| Ridge (alpha=1.0) | 0.9814 | 0.9808 |
| Random Forest (100 trees) | 0.9995 | 0.9968 |

- Best model: **Random Forest**, R2 = 0.9968 on the test set.
- Typical prediction error: **about 4.1%** (MAE on the log scale = 0.0403).
- The target is `log(1 + value_euro)`, so R2 and MAE are on the log scale.

## Dataset

FIFA players data (`fifa_players.csv`): 17,954 players, 51 columns. After cleaning: **15,675 outfield players**, 20 columns.
The dataset file is not included in this repo.

## Workflow

1. **Cleaning**: dropped columns that do not drive price (full name, birth date, body type, preferred foot, national team info, release clause), dropped rows without a market value, checked for duplicates, excluded goalkeepers (the skill scores do not fit their role).
2. **Outliers**: 2,069 players were above the IQR upper bound (EUR 5.19M). They were kept, because very high values are real stars, not errors.
3. **Feature engineering**:
   - `attacking_score`, `playmaking_score`, `athletic_score`, `defending_score`: averages of the related raw skill columns
   - `log_value_euro`: log transform of the target to reduce skew
   - `growth_potential` = potential - overall_rating
   - `age_group`: Young Talent (<22), Peak (22-28), Experienced (29-33), Veteran (34+)
4. **EDA** (4 questions):
   - Overall rating vs market value (correlation with log value: 0.95)
   - Impact of skill groups (playmaking strongest at 0.68, defending weakest at 0.24)
   - Effect of age (value rises to the peak and experienced groups, drops for veterans)
   - Growth potential vs price for young players (weak negative correlation, -0.27)
5. **Modeling**: one-hot encoding (first position only), 75/25 train/test split (`random_state=42`), 187 features. Compared Linear Regression, Ridge and Random Forest.
6. **Evaluation**: R2, MSE, MAE and a residual plot. Residuals are centered around zero with no clear pattern. Errors are slightly larger for low-value players.

## Limitations and next steps

- `wage_euro` is strongly related to market value and may partly reflect it. It may not be available in a real-world setting.
- Single train/test split, no cross-validation yet.
- Not done yet: feature importance, a run without `wage_euro`, a small demo app.

## How to run

1. Put `fifa_players.csv` next to the notebook (the notebook reads `/content/fifa_players.csv` in Google Colab, so change the path if you run it locally).
2. Install: `pip install numpy pandas matplotlib seaborn scikit-learn`
3. Open `players.ipynb` and run all cells.

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
