# %%
"""Load the UCL house price per square metre dataset."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

# %%
# Dataset 1: House price per square metre in England and Wales (EPO9W)
# Source: https://data.london.gov.uk/dataset/house-price-per-square-metre-in-england-and-wales-epo9w
HPM_URL = (
    "https://data.london.gov.uk/download/epo9w/"
    "e4a4f81e-d922-4d14-b6f7-9a4d8c09e9bc/hpm_la_2024.zip"
)

# Dataset 2: ONS local authority district boundaries (May 2023, generalised).
# The May 2023 vintage matches the 2023 LAD codes used in the house price dataset
# (published in 2024). It provides the LAD names, which the house price dataset
# does not include, and the shapes used for maps.
# Source: https://ckan.publishing.service.gov.uk/dataset/local-authority-districts-may-2023-boundaries-uk-bgc1
LAD_URL = (
    "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
    "Local_Authority_Districts_May_2023_UK_BGC_V2/FeatureServer/0/query"
)
RAW_DIR = Path(__file__).resolve().parents[1] / "raw_data"  # git-ignored


def _download(url: str = HPM_URL, raw_dir: Path = RAW_DIR) -> Path:
    """Download the zip file once and return its local path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / Path(url).name
    if not zip_path.exists():
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    return zip_path


def load(nrows: int | None = None) -> pd.DataFrame:
    """
    Load the England and Wales house price per square metre dataset.

    Source: https://data.london.gov.uk/dataset/house-price-per-square-metre-in-england-and-wales-epo9w

    Parameters
    ----------
    nrows
        Rows to read per CSV file. Use a small number for quick tests.

    Returns
    -------
    pd.DataFrame
        The raw data as published, with no cleaning or transformation.
    """
    zip_path = _download()
    extract_dir = zip_path.with_suffix("")
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_dir)

    files = sorted(extract_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {extract_dir}")
    return pd.concat((pd.read_csv(f, nrows=nrows) for f in files), ignore_index=True)


def _boundaries_path() -> Path:
    """Download the LAD boundaries GeoJSON to ``raw_data/`` if not cached."""
    path = RAW_DIR / "lad_2023_bgc.geojson"
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        params = {"where": "1=1", "outFields": "LAD23CD,LAD23NM", "f": "geojson"}
        r = requests.get(LAD_URL, params=params, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load_boundaries() -> gpd.GeoDataFrame:
    """
    Load ONS local authority district boundaries (May 2023, generalised).

    Source: https://ckan.publishing.service.gov.uk/dataset/local-authority-districts-may-2023-boundaries-uk-bgc1

    Returns
    -------
    gpd.GeoDataFrame
        Columns ``LAD23CD`` (code), ``LAD23NM`` (name) and ``geometry``,
        in British National Grid (EPSG:27700).
    """
    return gpd.read_file(_boundaries_path()).to_crs(27700)


def load_lad_names() -> pd.DataFrame:
    """
    Load the local authority code-to-name lookup (no geometry, no PROJ needed).

    Returns
    -------
    pd.DataFrame
        Columns ``LAD23CD`` (code) and ``LAD23NM`` (name).
    """
    features = json.loads(_boundaries_path().read_text(encoding="utf-8"))["features"]
    return pd.DataFrame([f["properties"] for f in features])[["LAD23CD", "LAD23NM"]]
