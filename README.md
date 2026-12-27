# EDS D100/D400 final project

Predicting house price per square metre in England and Wales (gamma GLM vs LightGBM).

## Marker's Quickstart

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

## AI use statement

I used AI to help me check some of the codes I wrote, debug and fix my coding errors, and do a final round of check of my figures, numbers and tables in the report before report submission.
