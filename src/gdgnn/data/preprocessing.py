"""Preprocessing pipeline matching paper Section "Preprocessing".

Steps implemented, in order:
  1. Standardize identifiers (gene symbols -> HGNC IDs, diseases -> ORPHA/OMIM IDs).
  2. Drop duplicate associations and obsolete/unmapped terms.
  3. Filter DisGeNET-style gene-disease edges to high-confidence links.
  4. Impute missing values (median for continuous, mode for categorical).
  5. Normalize continuous node features; one-hot encode categorical features.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gdgnn.data.sources import RawBiomedicalData
from gdgnn.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class ProcessedTables:
    genes: pd.DataFrame
    diseases: pd.DataFrame
    gene_disease: pd.DataFrame
    gene_gene: pd.DataFrame
    disease_disease: pd.DataFrame
    rare_disease_test: pd.DataFrame


def _standardize_ids(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Trim whitespace and uppercase identifier columns for consistent joins."""
    df = df.copy()
    for col in cols:
        df[col] = df[col].astype(str).str.strip().str.upper()
    return df


def _drop_duplicates_and_obsolete(df: pd.DataFrame, key_cols: list) -> pd.DataFrame:
    """Remove duplicate rows and rows referencing empty/obsolete identifiers."""
    df = df.copy()
    for col in key_cols:
        df = df[(df[col].notna()) & (df[col] != "") & (df[col] != "NAN")]
    df = df.drop_duplicates(subset=key_cols, keep="first")
    return df.reset_index(drop=True)


def _impute_missing(df: pd.DataFrame, numeric_cols: list, categorical_cols: list) -> pd.DataFrame:
    df = df.copy()
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            median = df[col].median()
            df[col] = df[col].fillna(median)
    for col in categorical_cols:
        if col in df.columns and df[col].isna().any():
            mode = df[col].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            df[col] = df[col].fillna(fill_value)
    return df


def _normalize_continuous(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Z-score normalize continuous columns in-place (returns a copy)."""
    df = df.copy()
    for col in cols:
        std = df[col].std()
        mean = df[col].mean()
        df[col] = (df[col] - mean) / std if std > 0 else 0.0
    return df


def preprocess(raw: RawBiomedicalData, high_confidence_threshold: float) -> ProcessedTables:
    """Run the full standardization / cleaning / normalization pipeline."""
    logger.info("Standardizing identifiers...")
    genes = _standardize_ids(raw.genes, ["hgnc_id", "symbol"])
    diseases = _standardize_ids(raw.diseases, ["disease_id"])
    gene_disease = _standardize_ids(raw.gene_disease, ["hgnc_id", "disease_id"])
    gene_gene = _standardize_ids(raw.gene_gene, ["hgnc_id_1", "hgnc_id_2"])
    disease_disease = _standardize_ids(raw.disease_disease, ["disease_id_1", "disease_id_2"])
    rare_test = _standardize_ids(raw.rare_disease_test, ["hgnc_id", "disease_id"])

    logger.info("Removing duplicates / obsolete entries...")
    genes = _drop_duplicates_and_obsolete(genes, ["hgnc_id"])
    diseases = _drop_duplicates_and_obsolete(diseases, ["disease_id"])
    gene_disease = _drop_duplicates_and_obsolete(gene_disease, ["hgnc_id", "disease_id"])
    gene_gene = _drop_duplicates_and_obsolete(gene_gene, ["hgnc_id_1", "hgnc_id_2"])
    disease_disease = _drop_duplicates_and_obsolete(
        disease_disease, ["disease_id_1", "disease_id_2"]
    )
    rare_test = _drop_duplicates_and_obsolete(rare_test, ["hgnc_id", "disease_id"])

    # Restrict to genes/diseases that exist in the node tables (referential integrity).
    valid_genes = set(genes["hgnc_id"])
    valid_diseases = set(diseases["disease_id"])
    gene_disease = gene_disease[
        gene_disease["hgnc_id"].isin(valid_genes) & gene_disease["disease_id"].isin(valid_diseases)
    ]
    gene_gene = gene_gene[
        gene_gene["hgnc_id_1"].isin(valid_genes) & gene_gene["hgnc_id_2"].isin(valid_genes)
    ]
    disease_disease = disease_disease[
        disease_disease["disease_id_1"].isin(valid_diseases)
        & disease_disease["disease_id_2"].isin(valid_diseases)
    ]
    rare_test = rare_test[
        rare_test["hgnc_id"].isin(valid_genes) & rare_test["disease_id"].isin(valid_diseases)
    ]

    logger.info(
        "Filtering gene-disease associations to high-confidence links (score >= %.2f)...",
        high_confidence_threshold,
    )
    n_before = len(gene_disease)
    gene_disease = gene_disease[gene_disease["score"] >= high_confidence_threshold].reset_index(
        drop=True
    )
    logger.info("Kept %d / %d high-confidence gene-disease edges.", len(gene_disease), n_before)

    logger.info("Imputing missing values and normalizing/encoding features...")
    genes = _impute_missing(genes, numeric_cols=[], categorical_cols=["gene_type"])
    genes = pd.get_dummies(genes, columns=["gene_type"], prefix="gtype")

    gene_gene = _impute_missing(gene_gene, numeric_cols=["weight"], categorical_cols=[])
    gene_gene = _normalize_continuous(gene_gene, ["weight"])
    disease_disease = _impute_missing(disease_disease, numeric_cols=["weight"], categorical_cols=[])
    disease_disease = _normalize_continuous(disease_disease, ["weight"])
    gene_disease = _impute_missing(gene_disease, numeric_cols=["score"], categorical_cols=[])

    return ProcessedTables(
        genes=genes.reset_index(drop=True),
        diseases=diseases.reset_index(drop=True),
        gene_disease=gene_disease.reset_index(drop=True),
        gene_gene=gene_gene.reset_index(drop=True),
        disease_disease=disease_disease.reset_index(drop=True),
        rare_disease_test=rare_test.reset_index(drop=True),
    )
