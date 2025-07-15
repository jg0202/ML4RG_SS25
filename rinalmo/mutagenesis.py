#!/usr/bin/env python3
import os, sys, gc, traceback
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from multimolecule import RnaTokenizer, RiNALMoModel

 
# CONFIG
region_length = 10
output_path = "/s/project/ml4rg_students/2025/project01/group04/data/rinalmo/mutagenesis_embeddings.tsv"
#similarity_path = "mutagenesis_similarity_both_utrs.tsv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

 
# LOAD DATA
df = pd.read_csv("/s/project/ml4rg_students/2025/project01/data/Table_EV4/Table_EV4.tsv", sep="\t")
df = df[df["UTR5_Sequence"].notna() & df["UTR3_Sequence"].notna()]
df = df[(df["UTR5_Sequence"].str.strip().str.len() > 0) & (df["UTR3_Sequence"].str.strip().str.len() > 0)].reset_index(drop=True)
print(f"→ Loaded {len(df)} transcripts from EV4")

 
# LOAD MODEL
tokenizer = RnaTokenizer.from_pretrained("multimolecule/rinalmo")
model = RiNALMoModel.from_pretrained("multimolecule/rinalmo").to(device)
model.eval()
hidden_dim = model.config.hidden_size
print(f"→ Using device: {device}, embedding size: {hidden_dim}")

 
# EMBEDDING FUNCTION
def embed_seq(seq: str) -> np.ndarray:
    inputs = tokenizer(seq, return_tensors="pt", padding=True, truncation=True, max_length=100).to(device)
    with torch.no_grad():
        out = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        summed = (out * mask).sum(dim=1)
        lengths = mask.sum(dim=1)
        vec = (summed / lengths).cpu().numpy().reshape(-1)
    del inputs, out, mask, summed, lengths
    torch.cuda.empty_cache()
    return vec

 
# MUTATION GENERATION
def generate_mutants(seq: str, region_start: int, region_length: int):
    bases = ['A', 'C', 'G', 'U']
    mutants = []

    region_end = region_start + region_length
    ref_region = seq[region_start:region_end]

    for i, nt in enumerate(ref_region):
        for alt in bases:
            if alt != nt:
                mutated_seq = seq[:region_start + i] + alt + seq[region_start + i + 1:]
                mutants.append({
                    'pos': region_start + i,
                    'ref_nt': nt,
                    'alt_nt': alt,
                    'mut_seq': mutated_seq
                })

    # Include the reference sequence
    mutants.append({'pos': None, 'ref_nt': None, 'alt_nt': None, 'mut_seq': seq})
    return mutants

 
# MAIN LOOP
results = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Mutagenesis"):
    gene_id = row["EnsemblGeneID"]
    full5 = row["UTR5_Sequence"].strip()
    full3 = row["UTR3_Sequence"].strip()

    if len(full5) < 100 or len(full3) < 100:
        continue

    seq5 = full5[-100:]
    seq3 = full3[:100]

    # 5' UTR mutation region (last 10 nt)
    region5_start = 90
    mutants5 = generate_mutants(seq5, region5_start, region_length)

    # 3' UTR mutation region (first 10 nt)
    region3_start = 0
    mutants3 = generate_mutants(seq3, region3_start, region_length)

    for mut in mutants5:
        try:
            vec = embed_seq(mut['mut_seq'])
            results.append({
                'gene_id': gene_id,
                'region': 'UTR5',
                'mut_pos': mut['pos'],
                'ref_nt': mut['ref_nt'],
                'alt_nt': mut['alt_nt'],
                **{f"emb_{i}": v for i, v in enumerate(vec)}
            })
        except Exception as e:
            print(f"Error in UTR5 at {gene_id}: {e}", file=sys.stderr)
            traceback.print_exc()

    for mut in mutants3:
        try:
            vec = embed_seq(mut['mut_seq'])
            results.append({
                'gene_id': gene_id,
                'region': 'UTR3',
                'mut_pos': mut['pos'],
                'ref_nt': mut['ref_nt'],
                'alt_nt': mut['alt_nt'],
                **{f"emb_{i}": v for i, v in enumerate(vec)}
            })
        except Exception as e:
            print(f"Error in UTR3 at {gene_id}: {e}", file=sys.stderr)
            traceback.print_exc()

 
# SAVE EMBEDDINGS
embed_df = pd.DataFrame(results)
embed_df.to_csv(output_path, sep="\t", index=False)
print(f"Saved {len(embed_df)} embeddings to {output_path}")

'''
# COSINE SIMILARITY (to reference)
ref_df = embed_df[embed_df['mut_pos'].isnull()]
mut_df = embed_df[embed_df['mut_pos'].notnull()]

similarity_results = []
for (gene_id, region), group in mut_df.groupby(["gene_id", "region"]):
    ref_row = ref_df[(ref_df["gene_id"] == gene_id) & (ref_df["region"] == region)]
    if ref_row.empty:
        continue
    ref_vec = ref_row.iloc[0, 6:].values

    for _, row in group.iterrows():
        mut_vec = row.iloc[6:].values
        sim = cosine_similarity([ref_vec], [mut_vec])[0][0]
        similarity_results.append({
            "gene_id": gene_id,
            "region": region,
            "mut_pos": row["mut_pos"],
            "ref_nt": row["ref_nt"],
            "alt_nt": row["alt_nt"],
            "cosine_similarity": sim
        })

sim_df = pd.DataFrame(similarity_results)
sim_df.to_csv(similarity_path, sep="\t", index=False)
print(f" Saved cosine similarity results to {similarity_path}")
'''