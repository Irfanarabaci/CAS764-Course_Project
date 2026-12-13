"""
Finds candidate duplicate pairs: encodes every record with Sentence-BERT and keeps each record's k most similar records 
(cosine similarity --> min-sim).

Prompt:

python scale_pairs.py records_music.csv --text-columns title artist album year length language --out pairs_music.csv
python scale_pairs.py records_dblpacm.csv --text-columns title authors venue year --out pairs_dblpacm.csv

"""
import argparse
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# In text_make, we create a list of strings for each record by concatenating the specified text columns with their column names. 
# This is used to prepare the text data for encoding with Sentence-BERT.
def text_make(df, columns):
    out = columns[0] + ": " + df[columns[0]].fillna("").astype(str)
    for c in columns[1:]:
        out = out + " | " + c + ": " + df[c].fillna("").astype(str)
    return out.tolist()


# In encoding, we encode the list of texts using the specified Sentence-BERT model and save the embeddings 
# Also we saved it as a .npy file for future use. The embeddings are normalized to have unit length.
def encoding(texts, model_name, out_path, batch_size=128):
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    np.save(out_path, emb)
    return emb


# In search_pairs, we compute the cosine similarity between all pairs of embeddings and keep
# thresholded pairs based on the specified minimum similarity.
def search_pairs(emb, ids, k, min_sim, out_path):
    n = emb.shape[0]
    k = min(k, n - 1)
    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    top = np.argpartition(sims, -k, axis=1)[:, -k:]
    rows = np.repeat(np.arange(n), k)
    cols = top.ravel()
    scores = sims[rows, cols]
    keep = scores >= min_sim
    pairs = pd.DataFrame({"rec_a": np.minimum(rows, cols)[keep], "rec_b": np.maximum(rows, cols)[keep], "similarity": scores[keep].round(5)})
    pairs = pairs.drop_duplicates(["rec_a", "rec_b"])     # same pair found from both sides
    pairs["rec_a"], pairs["rec_b"] = ids[pairs["rec_a"].values], ids[pairs["rec_b"].values]
    pairs.to_csv(out_path, index=False)
    return len(pairs)

# In main, we read the input records CSV file, encode the specified text columns using Sentence-BERT,
# and find candidate duplicate pairs based on cosine similarity. The resulting pairs are saved to the specified 
# output CSV file.
# Little note: model is all-MiniLM-L6-v2 because it is the fastest and smallest model and 
# threshold is 0.5 because it is a good balance between recall and precision for our use case.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--text-columns", nargs="+", default=["text"])
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-sim", type=float, default=0.5)
    ap.add_argument("--out", default="pairs.csv")
    a = ap.parse_args()
    records = pd.read_csv(a.records)
    ids = records["record_id"].values
    t0 = time.time()
    texts = text_make(records, a.text_columns)
    emb_path = f"emb_{a.model.replace('/', '_')}.npy"
    print(f"Encoding {len(texts):,} records with {a.model} -> {emb_path}")
    emb = encoding(texts, a.model, emb_path)
    print(f"Embeddings ready: {emb.shape}  ({time.time() - t0:.0f}s)")
    t1 = time.time()
    n_pairs = search_pairs(emb, ids, a.k, a.min_sim, a.out)
    print(f"Done: {n_pairs:,} candidate pairs -> {a.out}  ({time.time() - t1:.0f}s search)")

if __name__ == "__main__":
    main()
