import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np  
import torch
from transformers import AutoTokenizer, AutoModel, TrainingArguments, Trainer
from sklearn.model_selection import KFold
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from matplotlib.colors import LinearSegmentedColormap
from tqdm import tqdm
import argparse
torch.cuda.empty_cache()




def run_esm2(input, model, device, batch_size, seqs):
    out_list = []
    for i in tqdm(range(0, len(input["input_ids"]), batch_size)):
        batch_input_ids = input['input_ids'][i:i+batch_size].to(device)
        batch_attention_mask = input['attention_mask'][i:i+batch_size].to(device)
        with torch.no_grad():
            with torch.autocast('cuda'):
                output = model(input_ids=batch_input_ids, attention_mask=batch_attention_mask)['last_hidden_state'].float()
                output = output.mean(1).squeeze().detach().half().cpu()
                out_list.append(output)

    out_list = torch.cat(out_list, dim=0)
    out_df = pd.DataFrame(out_list)
    out_df = out_df.add_prefix("logit_")
    out_df['EnsemblGeneID'] = seqs['EnsemblGeneID']
    return out_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ESM-2 model on protein sequences.")
    parser.add_argument('model_path', type=str)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--batch_size', type=int, default=4)
    args = parser.parse_args()

    seqs = pd.read_csv('data/paper/Table_EV4.tsv', sep='\t')
    seqs = seqs[['EnsemblGeneID','ProteinSequence']]
    # 0.14% of seq are longer than 5000
    seqs = seqs[seqs['ProteinSequence'].str.len() < 5000].reset_index(drop=True)
    print(seqs.shape)
    if args.test:
        seqs = seqs.iloc[:10]
        
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    inputs = tokenizer(list(seqs['ProteinSequence']), return_tensors="pt", padding=True, truncation=True, max_length=1024)

    model = AutoModel.from_pretrained(args.model_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    logits_df = run_esm2(inputs, model, device, args.batch_size, seqs)

    model_name = os.path.basename(os.path.normpath(args.model_path))
    output_file = f"data/{model_name}_embeddings_1024.tsv"

    logits_df.to_csv(output_file, sep='\t', index=False)


