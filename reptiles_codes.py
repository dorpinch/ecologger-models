"""
Name codes for the reptiles missing from BioCLIP 2.5's published list, made with BioCLIP 2.5's own text part:
the names (classification and common name) come from BioCLIP 2's list; each code is the mean of the 80 sentence
patterns of "<classification> with common name <common>" (as close as the published codes can be reproduced).
Saves reptiles\names.json and reptiles\codes.npy (rows, float32); stops and continues where it was.
"""
import json
import os
import time

import numpy as np
import open_clip
import torch
from huggingface_hub import hf_hub_download

from bioclip.predict import OPENA_AI_IMAGENET_TEMPLATE as TEMPLATES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reptiles")
os.makedirs(OUT, exist_ok=True)
REPO = "imageomics/TreeOfLife-200M"
MODEL = "hf-hub:imageomics/bioclip-2.5-vith14"
REPTILES = {"Squamata", "Testudines", "Crocodylia", "Rhynchocephalia", "Reptilia"}

names2 = json.load(open(hf_hub_download(REPO, "embeddings/txt_emb_species.json", repo_type="dataset"), encoding="utf-8"))
names25 = json.load(open(hf_hub_download(REPO, "embeddings/txt_emb_bioclip-2.5-vith14.json", repo_type="dataset"), encoding="utf-8"))
have = {(r[-2] + " " + r[-1]).lower() for r, _ in names25 if r[-2] and r[-1]}
todo, seen = [], set()
for ranks, common in names2:
    if not (REPTILES & set(ranks[1:4])) or not ranks[-2] or not ranks[-1]:
        continue
    # skip broken entries: the genus one capitalised word, the epithet one lowercase word
    if not ranks[-2][:1].isupper() or " " in ranks[-2] or not all(ch.islower() or ch == "-" for ch in ranks[-1]):
        continue
    key = (ranks[-2] + " " + ranks[-1]).lower()
    if key in have or key in seen:
        continue
    seen.add(key)
    todo.append([ranks, common])
# Israel's reptiles first (recorded on iNaturalist, and the test photos), so the test can run before the rest is done
first = set()
for f in (os.path.join(HERE, "test_photos", "labels.json"),):
    if os.path.exists(f):
        first |= {it["species"].lower() for it in json.load(open(f, encoding="utf-8"))}
isr = os.path.join(HERE, "israel_taxa.json")  # optional: a JSON list of species to do first
if os.path.exists(isr):
    first |= {k.lower() for k in json.load(open(isr, encoding="utf-8"))}
import random
import sys
if "--sample" in sys.argv:
    # a test: the reptiles of the test photos, and a random 1% of the others
    photos = {it["species"].lower() for it in json.load(open(os.path.join(HERE, "test_photos", "labels.json"), encoding="utf-8")) if it["group"] == "reptile"}
    key = lambda x: (x[0][-2] + " " + x[0][-1]).lower()
    rest = [x for x in todo if key(x) not in photos]
    random.seed(1)
    todo = [x for x in todo if key(x) in photos] + random.sample(rest, round(len(rest) * 0.01))
    print("sample:", len(todo), "species (", sum(1 for x in todo if key(x) in photos), "from the test photos )", flush=True)
else:
    todo.sort(key=lambda x: (x[0][-2] + " " + x[0][-1]).lower() not in first)
print("reptile species to add:", len(todo), flush=True)
json.dump(todo, open(os.path.join(OUT, "names.json"), "w", encoding="utf-8"))

part = os.path.join(OUT, "codes.partial.npy")
codes = list(np.load(part)) if os.path.exists(part) else []
model, _, _ = open_clip.create_model_and_transforms(MODEL)
tok = open_clip.get_tokenizer(MODEL)
model.eval()
torch.set_num_threads(os.cpu_count() or 8)
t0, n0 = time.time(), len(codes)
with torch.no_grad():
    for i in range(len(codes), len(todo)):
        ranks, common = todo[i]
        name = " ".join(r for r in ranks if r) + (" with common name " + common if common else "")
        f = model.encode_text(tok([tp(name) for tp in TEMPLATES]), normalize=True).mean(0)
        codes.append((f / f.norm()).numpy())
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            np.save(part, np.stack(codes))
            rate = (i + 1 - n0) / (time.time() - t0)
            print(f"{i + 1} of {len(todo)}  ({rate:.2f} a second, ~{(len(todo) - i - 1) / rate / 60:.0f} min left)", flush=True)
np.save(os.path.join(OUT, "codes.npy"), np.stack(codes))
print("done", flush=True)
