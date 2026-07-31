"""Loaders for the raw biomedical data sources described in the paper (Section 3).

Expected file formats (CSV, placed under ``data/raw/`` — see README for how to
obtain real data). Column names are the canonical schema this codebase uses;
``scripts/prepare_data.py`` documents how to map real downloads (HGNC,
OMIM/Orphanet, DisGeNET, STRING/BioGRID, HPO) onto this schema.

genes.csv (HGNC gene list)
    hgnc_id, symbol, gene_type

diseases.csv (OMIM + Orphanet rare disease catalog)
    disease_id, name, source ("OMIM" | "Orphanet")

gene_disease_associations.csv (DisGeNET-style GDAs)
    hgnc_id, disease_id, score, source

gene_gene_interactions.csv (STRING/BioGRID PPIs, optionally co-expression)
    hgnc_id_1, hgnc_id_2, weight

disease_disease_similarity.csv (precomputed HPO-overlap similarity) OR
hpo_annotations.csv (disease_id, hpo_id) from which similarity is computed
    disease_id_1, disease_id_2, weight

rare_disease_ground_truth.csv (Ehrhart et al. 2021 rare-disease test set)
    hgnc_id, disease_id
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class RawBiomedicalData:
    """Container for the raw tables described in the paper's Data Sources subsection."""

    genes: pd.DataFrame
    diseases: pd.DataFrame
    gene_disease: pd.DataFrame
    gene_gene: pd.DataFrame
    disease_disease: pd.DataFrame
    rare_disease_test: pd.DataFrame


REQUIRED_COLUMNS = {
    "genes": {"hgnc_id", "symbol", "gene_type"},
    "diseases": {"disease_id", "name", "source"},
    "gene_disease": {"hgnc_id", "disease_id", "score", "source"},
    "gene_gene": {"hgnc_id_1", "hgnc_id_2", "weight"},
    "disease_disease": {"disease_id_1", "disease_id_2", "weight"},
    "rare_disease_test": {"hgnc_id", "disease_id"},
}


def _load_csv(path: Path, required_cols: set) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected data file not found: {path}. Run "
            f"scripts/generate_synthetic_data.py to create a runnable synthetic "
            f"dataset, or place real source files following the schema in "
            f"src/gdgnn/data/sources.py."
        )
    df = pd.read_csv(path)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df


def load_raw_data(data_cfg: dict) -> RawBiomedicalData:
    """Load all raw tables from ``data_cfg['raw_dir']`` per the config file names."""
    raw_dir = Path(data_cfg["raw_dir"])
    return RawBiomedicalData(
        genes=_load_csv(raw_dir / data_cfg["genes_file"], REQUIRED_COLUMNS["genes"]),
        diseases=_load_csv(raw_dir / data_cfg["diseases_file"], REQUIRED_COLUMNS["diseases"]),
        gene_disease=_load_csv(
            raw_dir / data_cfg["gene_disease_file"], REQUIRED_COLUMNS["gene_disease"]
        ),
        gene_gene=_load_csv(
            raw_dir / data_cfg["gene_gene_file"], REQUIRED_COLUMNS["gene_gene"]
        ),
        disease_disease=_load_csv(
            raw_dir / data_cfg["disease_disease_file"], REQUIRED_COLUMNS["disease_disease"]
        ),
        rare_disease_test=_load_csv(
            raw_dir / data_cfg["rare_disease_test_file"], REQUIRED_COLUMNS["rare_disease_test"]
        ),
    )
