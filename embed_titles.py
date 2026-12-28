"""Encode distinct study titles locally. No titles are sent to the model host."""
import argparse
import re
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from prepare_history import DATABASE

PRIVATE = DATABASE.parent
MODEL = PRIVATE / "minilm"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


def normalize(title):
    return " ".join(re.sub(r"(?i)#(?:shorts?|viral|fyp|trending)\b", "", title).split()) or title


def study():
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        d = pd.read_sql("SELECT rowid AS event, period, title, sequence, session, prior_starts "
                        "FROM starts WHERE study=1 ORDER BY time", db)
    d["text"] = d.title.map(normalize)
    return d


def encode(titles):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModel

    torch.set_num_threads(min(torch.get_num_threads(), 6))
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    model = AutoModel.from_pretrained(MODEL, local_files_only=True).eval()
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(titles), 128):
            batch = tokenizer.encode_batch(titles[i:i+128])
            ids = torch.tensor([b.ids for b in batch])
            mask = torch.tensor([b.attention_mask for b in batch])
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            weights = mask.unsqueeze(-1)
            means = (hidden * weights).sum(1) / weights.sum(1)
            vectors.append(torch.nn.functional.normalize(means).numpy())
            if i % 2560 == 0:
                print(i, "of", len(titles), flush=True)
    return np.vstack(vectors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download model files only")
    if parser.parse_args().download:
        from huggingface_hub import snapshot_download
        snapshot_download("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                          revision=REVISION, local_dir=MODEL,
                          allow_patterns=["*.json", "model.safetensors", "sentencepiece.bpe.model"],
                          ignore_patterns=["*/*"])
    else:
        titles = sorted(study().text.unique(), key=lambda t: (len(t), t))
        np.savez(PRIVATE / "vectors.npz", titles=titles, vectors=encode(titles))
