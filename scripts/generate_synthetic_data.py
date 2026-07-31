#!/usr/bin/env python
"""Generate a synthetic but structurally realistic gene-disease dataset.

ASSUMPTION (documented in README): DisGeNET, OMIM, Orphanet, HGNC,
STRING/BioGRID, and HPO all require registration/licensed downloads and are
not redistributable here. This script generates a synthetic dataset with the
same schema (see src/gdgnn/data/sources.py) and comparable structure:
genes/diseases are grouped into latent functional "modules" (proxy for
biological pathways / phenotype families), with edges generated more
densely within a module than across modules -- this gives the graph the
kind of community structure that makes network-topology-based link
prediction meaningful, analogous to real PPI/GDA/HPO-similarity networks.

To use real data instead, populate data/raw/ with CSVs following the schema
documented in src/gdgnn/data/sources.py and skip this script.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(
    num_genes: int,
    num_diseases: int,
    num_modules: int,
    num_rare_diseases: int,
    seed: int,
    out_dir: Path,
) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Genes (HGNC-like) ---
    gene_ids = [f"HGNC:{i:05d}" for i in range(num_genes)]
    gene_symbols = [f"GENE{i}" for i in range(num_genes)]
    gene_type = rng.choice(
        ["protein-coding", "pseudogene", "ncRNA"], size=num_genes, p=[0.85, 0.08, 0.07]
    )
    gene_module = rng.integers(0, num_modules, size=num_genes)
    genes_df = pd.DataFrame(
        {"hgnc_id": gene_ids, "symbol": gene_symbols, "gene_type": gene_type}
    )

    # --- Diseases (OMIM/Orphanet rare disease catalog) ---
    disease_ids = [f"ORPHA:{i:05d}" for i in range(num_diseases)]
    disease_names = [f"Rare Syndrome {i}" for i in range(num_diseases)]
    disease_source = rng.choice(["OMIM", "Orphanet"], size=num_diseases, p=[0.4, 0.6])
    disease_module = rng.integers(0, num_modules, size=num_diseases)
    diseases_df = pd.DataFrame(
        {"disease_id": disease_ids, "name": disease_names, "source": disease_source}
    )

    # --- Gene-Gene interactions (STRING/BioGRID-like PPI) ---
    gg_rows = []
    p_in, p_out = 0.03, 0.0006
    for i in range(num_genes):
        same_module = np.where(gene_module == gene_module[i])[0]
        same_module = same_module[same_module > i]
        if len(same_module) > 0:
            mask = rng.random(len(same_module)) < p_in
            for j in same_module[mask]:
                gg_rows.append((gene_ids[i], gene_ids[j], rng.uniform(0.4, 1.0)))
        diff_module = np.where(gene_module != gene_module[i])[0]
        diff_module = diff_module[diff_module > i]
        if len(diff_module) > 0:
            n_sample = rng.binomial(len(diff_module), p_out)
            if n_sample > 0:
                chosen = rng.choice(diff_module, size=n_sample, replace=False)
                for j in chosen:
                    gg_rows.append((gene_ids[i], gene_ids[j], rng.uniform(0.1, 0.5)))
    gene_gene_df = pd.DataFrame(gg_rows, columns=["hgnc_id_1", "hgnc_id_2", "weight"])

    # --- Disease-Disease similarity (HPO-overlap-like) ---
    dd_rows = []
    p_in, p_out = 0.06, 0.001
    for i in range(num_diseases):
        same_module = np.where(disease_module == disease_module[i])[0]
        same_module = same_module[same_module > i]
        if len(same_module) > 0:
            mask = rng.random(len(same_module)) < p_in
            for j in same_module[mask]:
                dd_rows.append((disease_ids[i], disease_ids[j], rng.uniform(0.3, 1.0)))
        diff_module = np.where(disease_module != disease_module[i])[0]
        diff_module = diff_module[diff_module > i]
        if len(diff_module) > 0:
            n_sample = rng.binomial(len(diff_module), p_out)
            if n_sample > 0:
                chosen = rng.choice(diff_module, size=n_sample, replace=False)
                for j in chosen:
                    dd_rows.append((disease_ids[i], disease_ids[j], rng.uniform(0.05, 0.3)))
    disease_disease_df = pd.DataFrame(dd_rows, columns=["disease_id_1", "disease_id_2", "weight"])

    # --- Gene-Disease associations (DisGeNET-like GDAs) ---
    rare_disease_flags = np.zeros(num_diseases, dtype=bool)
    rare_disease_idx = rng.choice(num_diseases, size=num_rare_diseases, replace=False)
    rare_disease_flags[rare_disease_idx] = True

    gd_pairs = set()
    gd_rows = []
    p_in, p_out = 0.05, 0.0008
    for d in range(num_diseases):
        same_module_genes = np.where(gene_module == disease_module[d])[0]
        mask = rng.random(len(same_module_genes)) < p_in
        for g in same_module_genes[mask]:
            gd_pairs.add((g, d))
        diff_module_genes = np.where(gene_module != disease_module[d])[0]
        n_sample = rng.binomial(len(diff_module_genes), p_out)
        if n_sample > 0:
            chosen = rng.choice(diff_module_genes, size=n_sample, replace=False)
            for g in chosen:
                gd_pairs.add((g, d))

    # Hold out a fraction of TRUE links for rare diseases as a fully
    # separate "Ehrhart-style" ground-truth benchmark, disjoint from the
    # main DisGeNET-like association table used for train/val/test.
    rare_holdout = set()
    main_pairs = set()
    for (g, d) in gd_pairs:
        if rare_disease_flags[d] and rng.random() < 0.5:
            rare_holdout.add((g, d))
        else:
            main_pairs.add((g, d))

    for (g, d) in main_pairs:
        same = gene_module[g] == disease_module[d]
        score = rng.uniform(0.5, 1.0) if same else rng.uniform(0.1, 0.6)
        source = rng.choice(["DisGeNET", "OMIM", "Orphanet"])
        gd_rows.append((gene_ids[g], disease_ids[d], round(float(score), 3), source))
    gene_disease_df = pd.DataFrame(
        gd_rows, columns=["hgnc_id", "disease_id", "score", "source"]
    )

    rare_rows = [(gene_ids[g], disease_ids[d]) for (g, d) in rare_holdout]
    rare_df = pd.DataFrame(rare_rows, columns=["hgnc_id", "disease_id"])

    genes_df.to_csv(out_dir / "genes.csv", index=False)
    diseases_df.to_csv(out_dir / "diseases.csv", index=False)
    gene_gene_df.to_csv(out_dir / "gene_gene_interactions.csv", index=False)
    disease_disease_df.to_csv(out_dir / "disease_disease_similarity.csv", index=False)
    gene_disease_df.to_csv(out_dir / "gene_disease_associations.csv", index=False)
    rare_df.to_csv(out_dir / "rare_disease_ground_truth.csv", index=False)

    print(f"Wrote synthetic dataset to {out_dir}:")
    print(f"  genes: {len(genes_df)}, diseases: {len(diseases_df)}")
    print(f"  gene-gene edges: {len(gene_gene_df)}, disease-disease edges: {len(disease_disease_df)}")
    print(f"  gene-disease associations: {len(gene_disease_df)}")
    print(f"  rare-disease held-out ground truth: {len(rare_df)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-genes", type=int, default=2000)
    parser.add_argument("--num-diseases", type=int, default=500)
    parser.add_argument("--num-modules", type=int, default=20)
    parser.add_argument("--num-rare-diseases", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="data/raw")
    args = parser.parse_args()

    generate(
        num_genes=args.num_genes,
        num_diseases=args.num_diseases,
        num_modules=args.num_modules,
        num_rare_diseases=args.num_rare_diseases,
        seed=args.seed,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
