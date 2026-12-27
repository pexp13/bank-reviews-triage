"""Эмбеддинги отзывов: python scripts/embed.py cointegrated/rubert-tiny2"""
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from triage.data import ROOT, load

name = sys.argv[1]
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else torch.get_num_threads())
tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
df = load()
order = np.argsort([len(t) for t in df["text"]])
vecs = np.zeros((len(df), model.config.hidden_size), dtype=np.float32)
with torch.inference_mode():
    for b in range(0, len(order), 32):
        i = order[b:b + 32]
        enc = tok([df["text"].iloc[j] for j in i], padding=True, truncation=True, max_length=512, return_tensors="pt")
        h, m = model(**enc).last_hidden_state, enc["attention_mask"].unsqueeze(-1)
        vecs[i] = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).numpy()
out = ROOT / "cache" / f"emb_{name.split('/')[-1]}.npz"
out.parent.mkdir(exist_ok=True)
np.savez(out, ids=df["id"].to_numpy(), vecs=vecs)
print(out, vecs.shape)
