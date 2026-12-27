# Drivers of house prices in England and Wales

Which factors drive the price per square metre of houses sold in England and Wales, 1995-2024? I compare a gamma GLM with LightGBM (both with a log link / gamma loss) on 22.4M EPC-linked sales from the UCL *House price per square metre* dataset, and interpret the best model with partial dependence and SHAP.

**Headline findings**

- **Location and year dominate.** Year and local authority (LAD) are the two most important features under both SHAP and permutation importance, well ahead of property type, room count and construction age.
- **London premium.** Moving from outside London (Bolsover) to inside London (Southwark) adds close to £4,000/m², all else equal.
- **Prices rose more than five-fold.** Price per m² climbs from about £700 (1995) to about £3,800 (2024), with a dip in 2008-2010 and a plateau from 2022.
- **LightGBM beats the GLM.** Test deviance falls by 24% (0.1053 to 0.0804) and MAE from £552 to £459 per m².

## Contents

1. [Installing the package for analysis](#installing-the-package-for-analysis)
2. [Project structure](#project-structure)
3. [Data description](#data-description)
4. [Analysis summary](#analysis-summary): [EDA](#1-exploratory-data-analysis-and-cleaning), [modelling](#2-modelling), [interpretation](#3-model-interpretation), [conclusion](#4-conclusion-and-next-steps)
5. [AI use statement](#ai-use-statement)

## Installing the package for analysis

Requires [conda](https://docs.conda.io/) (or Miniforge/Mamba). Run all commands from the repository root.

1. Create and activate the environment, and install the repository as a package (the environment is named `eds_final`, from `environment.yml`). Run these from the repository root, the folder containing `environment.yml`, in an Anaconda Prompt or other conda-enabled terminal:

   ```
   conda env create -f environment.yml
   conda activate eds_final
   python -m pip install -e .
   ```
      If plotting later fails with a font error (for example a `matplotlib` traceback about `DejaVuSans.ttf` or a missing or empty font file), conda's package cache was probably damaged during installation. Repair it as follows in the activated environment, from any folder (Windows `cmd` or Anaconda Prompt):

   ```
   conda clean --packages --tarballs -y
   conda install -n eds_final -c conda-forge --force-reinstall --no-deps matplotlib-base
   del "%USERPROFILE%\.matplotlib\fontlist-*.json"
   python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig, ax = plt.subplots(); ax.set_title('test'); fig.tight_layout(); print('ok')"
   ```

   The last command should print `ok`. On macOS or Linux, replace the `del` line with `rm -f ~/.cache/matplotlib/fontlist-*.json`.

   if the above error is fixed, re-run step 1.

2. Run the unit tests:

   ```
   python -m pytest
   ```

3. Build the prepared dataset `data/prepared_v1.parquet` from the raw download (about 1.2 GB, cached in `raw_data/`; this takes a while and needs enough memory for about 22M rows):

   ```
   python -m data.prepare
   ```

4. Reproduce the exploratory analysis and cleaning: run `eda_cleaning.ipynb` top to bottom (kernel: `eds_final`). Figures are saved to `figures/` and tables to `tables/`.

5. Train, tune and evaluate the models (reads `data/prepared_v1.parquet`; writes metrics, importance tables and figures to `tables/` and `figures/`):

   ```
   python model_training.py
   ```

   Sensitivity analysis on sales from 2008 onwards only (training and test), run separately; it writes to the `post2008/` subfolders of `tables/`, `figures/` and `models/`:

   ```
   python model_training.py --sample post2008
   ```

Optional, for development: `pre-commit install` enables the code-quality hooks (black, isort, flake8, docformatter, mypy). Run them on all files with `pre-commit run --all-files`.

All random steps use `random_state=1209`; the train/test split is ID-based (hash of `transactionid`).

## Project structure

- `data/`: loading functions (`load_data.py`) and the preparation script (`prepare.py`)
- `preprocessing/`: cleaning functions (`cleaning.py`) and summary tables (`summaries.py`)
- `plotting/`: plotting functions for the EDA (`eda.py`) and for model evaluation (`model.py`)
- `feature_engineering/`: custom scikit-learn transformer (`transformers.py`) and feature pipelines (`pipelines.py`)
- `modelling/`: model pipelines, hyperparameter tuning, ID-based split and evaluation
- `feature_engineering/` and `modelling/` hold the transformer, pipelines, tuning and evaluation code
- `tests/`: unit tests
- `eda_cleaning.ipynb`: exploratory data analysis and cleaning
- `model_training.py`: modelling script

Every figure and table in the report is produced by code in this repository: the notebook (EDA and cleaning) and `model_training.py` (models).

## Data description

Source: [House Price per Square Metre in England and Wales](https://data.london.gov.uk/dataset/house-price-per-square-metre-in-england-and-wales-epo9w) (UCL, via the London Datastore). The table below follows the dataset's own field explanations (Readme.pdf).

| Field name | Explanation | Data resource | Example |
|---|---|---|---|
| `priceper` | House price per square metre (unit: £/m²) | Authors' own | 4070.652 |
| `year` | Year when the sale was completed | Authors' own | 2014 |
| `dateoftransfer` | Date when the sale was completed | Land Registry Price Paid Data | 11/3/2014 |
| `propertytype` | Type of house: D = Detached, S = Semi-Detached, T = Terraced, F = Flats/Maisonettes | Land Registry Price Paid Data | F |
| `duration` | Tenure of the property: freehold (F), leasehold (L) | Land Registry Price Paid Data | L |
| `price` | Sale price (transfer deed) | Land Registry Price Paid Data | 187250 |
| `postcode` | Postcode of the property | HM Land Registry Price Paid Data | KT22 7LN |
| `lad21cd` | 2021 local authority district code | NSPL | E07000210 |
| `transactionid` | Transaction unique identifier | HM Land Registry Price Paid Data | {5F2B8B60-B9D0-4F00-8561-8BBF0C991BE1} |
| `id` | Unique identifier in Domestic EPCs | Authors' own | 10000000 |
| `tfarea` | Total floor area (m²) | Domestic EPCs | 65 |
| `numberrooms` | Number of habitable rooms | Domestic EPCs | 3 |
| `classt` | Relationship during address matching: 11 = one Land Registry record linked to one EPC; 12 = one Land Registry record linked to more than one EPC | Authors' own | 12 |
| `CURRENT_ENERGY_EFFICIENCY` | Current energy efficiency rating of the property | Domestic EPCs | 69 |
| `POTENTIAL_ENERGY_EFFICIENCY` | Potential energy efficiency rating of the property | Domestic EPCs | 91 |
| `CONSTRUCTION_AGE_BAND` | Age band when the building part was constructed | Domestic EPCs | England and Wales: 1996-2002 |

**Notes**

- The 2024 version (used here) replaces `id` with `lmk_key` (the EPC identifier), and may use a newer local authority code than `lad21cd`.
- The data is uncorrected, so it includes null, zero and implausible prices and floor areas.
- Public EPC data starts in 2008, so the match rate is very low before then.

## Analysis summary

This section distils the written report. Every figure and table below is produced by code in this repository: the notebook `eda_cleaning.ipynb` (EDA and cleaning, `figures/eda/`) and `model_training.py` (models, `figures/` and `tables/`).

### 1. Exploratory data analysis and cleaning

**Location sets the price level.** Joining the data to ONS Local Authority boundaries shows a steep gradient in median price per m² radiating from London outwards to Wales and the Midlands, so the LAD is included as a feature.

![Median price per m2 by LAD](figures/eda/median_priceper_by_lad.png)

**Year effects are non-linear and uneven across cities.** London pulls clearly away from other large cities. Median price per m² rises at an increasing pace from 1995 to 2007, then falls and flattens in 2007-2009. Year is therefore one-hot encoded as a free-form effect instead of a linear trend.

![Median sale price and price per m2 by city](figures/eda/median_by_city.png)

**Cleaning steps**

1. Load all local-authority files of the 2024 release (22,449,587 rows) and merge with ONS May 2023 LAD boundaries.
2. Parse the transfer date and flag sales from 2008 (defines the sensitivity sample).
3. Treat zero floor areas and room counts as missing, then mean-impute with missing indicators. Missingness coincides with the "NO DATA!" age band and rises after 2008, so dropping rows would bias the sample (Bertsimas et al., 2024).
4. Winsorise floor area at its 0.1% and 99.99% quantiles (22.7 to 903 m²) and room counts at 1 and 20. Recompute price per m² from price and winsorised floor area, then cap it at its 1% and 99.99% quantiles (£267-£37,037). Price itself is unchanged.
5. Map EPC efficiency scores to the ONS bands A-G.
6. Recode construction age into 11 mutually exclusive bands; "NO DATA!", "INVALID!" and blanks become missing.

**Target and features.** The target is price per m² (strictly positive, right-skewed, spread grows with level), so both pipelines use a gamma loss with a log link: effects are multiplicative and predictions non-negative. Nine features are used: year, LAD name, property type, tenure (`duration`), winsorised room count (`numberrooms_w`) plus a missing-rooms flag, current and potential energy bands, and construction age band. Floor area is excluded because it enters the target mechanically; room count is the size proxy.

![Price per m2 by feature](figures/eda/priceper_by_feature.png)

*These are raw relationships; each feature may be confounded by the others.*

### 2. Modelling

**Split and evaluation.** Sales are split 80/20 by a hash of `transactionid` (deterministic), with `random_state=1209` everywhere. The test set is used once. I report gamma deviance, deviance explained (D²), MAE and RMSE in £/m², and average bias.

**Pipelines**

- **P1: gamma GLM** (`glum`, log link). Year and all categoricals are one-hot encoded (first level dropped, unseen levels ignored); numerics are scaled to [0, 1]. A **spline variant** replaces year dummies and linear room count with cubic spline bases to test smooth non-linear effects.
- **P2: LightGBM** with the gamma objective (same loss and target as P1). Categoricals use LightGBM's native type; trees can learn interactions such as LAD × year.

**Tuning.** 5-fold cross-validation on a random 200,000-row subsample of the training set; the chosen settings are refitted on the full training set. P1 uses a grid over the elastic-net penalty; P2 a random search of 20 draws, with trees capped at 3,000 and chosen by early stopping on a 10% hold-out.

| Pipeline | Search (5-fold CV) | Selected hyperparameters | CV deviance |
|---|---|---|---|
| P1 (GLM) | Grid: alpha 1e-6 to 1e-2; l1_ratio 0, 0.5, 1 | alpha 1e-6; l1_ratio 0 | 0.1053 |
| P1 variant (splines) | Same grid | alpha 1e-6; l1_ratio 0 | 0.1065 |
| P2 (LGBM) | Random, 20 draws: learning rate, leaves, min child weight; early stopping | learning rate 0.02; num_leaves 255; min child weight 10; 578 trees | 0.0864 |

Source: `tables/glm_tuning.csv`, `tables/glm_splines_tuning.csv`, `tables/lgbm_tuning.csv`, `tables/final_hyperparameters.csv`.

- The penalty barely matters with millions of rows (CV deviance differences across `l1_ratio` are far below the fold standard deviation of 0.0010), so P1 is effectively unpenalised.
- P2's best learning rate and leaves sit at the edge of the searched ranges, but the five best draws differ by only 0.0003 in CV deviance, so wider ranges would probably gain little.

**Results on the test set**

| Sample | Pipeline | Deviance | D² | MAE (£/m²) | RMSE (£/m²) | Bias (£/m²) |
|---|---|---|---|---|---|---|
| Full sample | P1 (GLM) | 0.1053 | 0.784 | 552 | 964 | -4.5 |
| Full sample | P1 (GLM + splines) | 0.1066 | 0.781 | 555 | 967 | -5.9 |
| Full sample | **P2 (LGBM)** | **0.0804** | **0.835** | **459** | **818** | -3.6 |
| Post-2008 | P1 (GLM) | 0.0920 | 0.712 | 674 | 1,112 | +2.3 |
| Post-2008 | P1 (GLM + splines) | 0.0919 | 0.713 | 673 | 1,112 | +2.3 |
| Post-2008 | **P2 (LGBM)** | **0.0734** | **0.770** | **580** | **988** | -5.4 |

Source: `tables/model_metrics.csv` and `tables/post2008/model_metrics.csv`. Each sample is trained and tested separately.

P2 lowers test deviance by 24% relative to P1 and MAE from £552 to £459 per m². The spline variant does not improve on P1. The post-2008 sensitivity run gives the same ranking, so pre-2008 data quality does not drive the conclusions and the full sample is used.

![Predicted vs actual](figures/predicted_vs_actual.png)

*Predicted against actual price per m² on the test set (20,000 sales, log axes); the red line is perfect prediction. All models follow the diagonal and compress the highest prices; P2 has the tightest cloud.*

![LGBM learning curve](figures/lgbm_learning_curve.png)

*Training and validation deviance against number of trees (refit on 900,000 training sales, 100,000 held out; dashed line = tuned tree count). Validation deviance flattens after about 300 trees; at the tuned 578 trees training and validation are close (0.076 vs 0.084), and doubling the trees changes validation deviance only from 0.0835 to 0.0832, so there is no sign of overfitting.*

### 3. Model interpretation

**Feature importance.** Year and LAD are the top two features under both measures.

| Feature | P2 mean \|SHAP\| (£/m²) | P2 permutation (RMSE, £/m²) |
|---|---|---|
| year | 725 | 1,865 |
| LAD23NM | 682 | 2,087 |
| propertytype | 166 | 924 |
| numberrooms_w | 151 | 908 |
| CONSTRUCTION_AGE_BAND_clean | 135 | 895 |
| duration | 75 | 867 |

Source: `tables/shap_lgbm.csv`, `tables/importance_lgbm.csv`, `tables/importance_comparison_lgbm.csv`. Shuffling year raises RMSE to £1,865/m² from £818/m² for the unshuffled model.

**Partial dependence (top five features).**

![Partial dependence](figures/partial_dependence.png)

- **London premium:** all three models show a jump of close to £4,000/m² from outside London (Bolsover) to inside London (Southwark), all else equal.
- **Year:** price per m² rises from about £700 in 1995 to about £3,800 in 2024. Growth is fastest pre-2008, drops 2008-2010, rises again 2010-2022 and plateaus 2022-2024.
- **Property type:** detached homes are clearly the most expensive.
- **Rooms:** price per m² falls as room count rises (a "size discount"), possibly because very small homes such as studios trade at a premium; the discount almost disappears at four to nine rooms.
- **Construction age:** more recently built homes cost more; the most expensive were built 1991-2006.
- *Note:* City of London has an unusually small sample, and LightGBM performs poorly on it, which explains the dip in its estimate.

**SHAP decomposition of one sale.** The first test-set sale (a 1997 terraced house in Adur, actual £685/m²) starts from a baseline near £2,350. The year (1997) pulls it down by £1,488 in P1 and £1,738 in P2, partly offset by the local authority (+£207 in P1, +£279 in P2). Property type and age band subtract about £80-£170 each; other factors are negligible.

![SHAP decomposition](figures/shap_first_test_row_p1_p2.png)

### 4. Conclusion and next steps

**Conclusion.** Whether now is the time to buy depends on where and what. House prices have flattened in recent years, much like the pause after the financial crisis. Location is the dominant driver, well ahead of anything about the property itself; among properties, detached and more recently built homes command higher prices per m². These findings describe patterns in past sales and are not forecasts.

**Next steps**

1. Explore what drives the non-linear time trends in the PDPs: demand-side policies (e.g. the end of Help to Buy) and supply-side planning rules.
2. Use the postcode-level granularity of the data and merge GPS data to study amenities such as Tube stations and green space in London.
3. Replace the random ID split with a time-based split (train to 2022, test 2023-24). A random split can place repeat sales of the same property, or sales from the same LAD and year, in both train and test sets, which may make test scores optimistic, particularly for P2.

### References

- Bertsimas, D., Delarue, A. and Pauphilet, J. (2024) *Simple imputation rules for prediction with missing data: theoretical guarantees vs. empirical performance.* Transactions on Machine Learning Research. <https://arxiv.org/abs/2104.03158>
- Chi, B. and Dennett, A. *House price per square metre in England and Wales.* UCL, via the London Datastore. <https://data.london.gov.uk/dataset/house-price-per-square-metre-in-england-and-wales-epo9w>

## AI use statement

I used AI to help me check some of the codes I wrote, debug and fix my coding errors, and do a final round of check of my figures, numbers and tables in the report before report submission.
