"""
Identify organisms in photos with BioCLIP, helped by the place where the photo was taken.

Pick a model, then photos. The location comes from the photo (GPS in its EXIF data); when it has none, a map opens
to click the place. The species recorded around that place (from iNaturalist's public observation counts, read only)
are ranked up, and the top guesses are shown for species, genus and family, with and without the location.
"""
import gc
import json
import os
import threading
import tkinter as tk
import urllib.request
from tkinter import filedialog, scrolledtext, ttk

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from bioclip import TreeOfLifeClassifier, BIOCLIP_V1_MODEL_STR, BIOCLIP_V2_MODEL_STR

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(HERE, "settings.json")
TOP = 5
RADIUS_KM = 50
# weight of a species that was not recorded around the place (1 = recorded there); its genus counts a little
NOT_HERE = 0.01
GENUS_HERE = 0.1


class BioClip25(TreeOfLifeClassifier):
    """BioCLIP 2.5 Huge: pybioclip does not know it yet, so its names and name codes are read from where they are published."""
    REPO = "imageomics/TreeOfLife-200M"

    def get_txt_emb(self):
        path = hf_hub_download(self.REPO, "embeddings/txt_emb_bioclip-2.5-vith14.npy", repo_type="dataset")
        return torch.from_numpy(np.load(path))

    def get_txt_names(self):
        path = hf_hub_download(self.REPO, "embeddings/txt_emb_bioclip-2.5-vith14.json", repo_type="dataset")
        with open(path, encoding="utf-8") as fd:
            return json.load(fd)


# name shown -> (model, classifier class); sizes are the downloads, model and its name list together
MODELS = {
    "BioCLIP  (~1 GB)": ("hf-hub:imageomics/bioclip", TreeOfLifeClassifier),
    "BioCLIP 2  (~4.5 GB)": (BIOCLIP_V2_MODEL_STR, TreeOfLifeClassifier),
    "BioCLIP 2.5 Huge  (~7.3 GB, needs ~10 GB memory)": ("hf-hub:imageomics/bioclip-2.5-vith14", BioClip25),
}
assert BIOCLIP_V1_MODEL_STR == "hf-hub:imageomics/bioclip"


def load_settings():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(**kw):
    s = load_settings()
    s.update(kw)
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(s, f)


# ---------- the model ----------

class Loaded:
    """The model in use, with its names as arrays (species, genus, family, common name per name code)."""

    def __init__(self, label):
        model_str, cls = MODELS[label]
        self.label = label
        self.c = cls(model_str=model_str)
        sp, ge, fa, co = [], [], [], []
        for names in self.c.txt_names:
            sci = list(names[0]) + [""] * 7
            ge.append(sci[5])
            sp.append((sci[5] + " " + sci[6]).strip())
            fa.append(sci[4])
            co.append(names[1] if len(names) > 1 else "")
        self.species, self.genus, self.family, self.common = np.array(sp), np.array(ge), np.array(fa), co

    def probs(self, path):
        p = self.c.create_batched_probabilities_for_images([path], self.c.get_txt_embeddings(), batch_size=1)
        return next(iter(p.values())).numpy().astype(np.float64)


loaded = None


def get_model(label):
    global loaded
    if loaded is None or loaded.label != label:
        loaded = None
        gc.collect()
        show(f"Loading {label.split('  ')[0]} (the first time it downloads)...\n")
        loaded = Loaded(label)
    return loaded


# ---------- the place ----------

def photo_location(path):
    """Latitude and longitude from the photo's GPS data, or None."""
    try:
        gps = Image.open(path).getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None

        def deg(v, ref):
            d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
            return -d if ref in ("S", "W") else d
        return deg(gps[2], gps.get(1, "N")), deg(gps[4], gps.get(3, "E"))
    except Exception:
        return None


local_cache = {}


def local_species(lat, lng):
    """Species recorded within RADIUS_KM of the place on iNaturalist (research-grade), as a set of 'Genus species'."""
    key = (round(lat, 2), round(lng, 2))
    if key in local_cache:
        return local_cache[key]
    names = set()
    for page in range(1, 21):
        url = ("https://api.inaturalist.org/v1/observations/species_counts?quality_grade=research&per_page=500"
               f"&lat={lat:.4f}&lng={lng:.4f}&radius={RADIUS_KM}&page={page}")
        req = urllib.request.Request(url, headers={"User-Agent": "EcoLogger-BioCLIP-test"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        for res in data.get("results", []):
            words = res["taxon"]["name"].split()
            if len(words) >= 2:
                names.add(words[0] + " " + words[1])
        if page * 500 >= data.get("total_results", 0):
            break
    local_cache[key] = names
    return names


def pick_on_map(start):
    """A map window to click the place; returns (lat, lng) or None when skipped."""
    import tkintermapview
    result = {}
    done = threading.Event()

    def build():
        w = tk.Toplevel(root)
        w.title("Click where the photo was taken")
        w.geometry("800x600")
        m = tkintermapview.TkinterMapView(w, corner_radius=0)
        m.pack(fill=tk.BOTH, expand=True)
        m.set_position(*start)
        m.set_zoom(8)
        marker = {}

        def click(coords):
            if "m" in marker:
                marker["m"].delete()
            marker["m"] = m.set_marker(*coords)
            result["pos"] = coords
            ok.config(state=tk.NORMAL)
        m.add_left_click_map_command(click)
        bar = tk.Frame(w)
        bar.pack(fill=tk.X)
        ok = tk.Button(bar, text="Use this place", state=tk.DISABLED, command=lambda: (w.destroy(), done.set()))
        ok.pack(side=tk.RIGHT, padx=6, pady=6)
        tk.Button(bar, text="No location", command=lambda: (result.pop("pos", None), w.destroy(), done.set())).pack(side=tk.RIGHT, pady=6)
        w.protocol("WM_DELETE_WINDOW", lambda: (result.pop("pos", None), w.destroy(), done.set()))
        w.grab_set()

    root.after(0, build)
    done.wait()
    return result.get("pos")


# ---------- identifying ----------

def top_groups(p, keys, k=TOP):
    """Sums the chances per name (genus or family) and returns the k largest."""
    idx = np.nonzero(p > 1e-7)[0]
    sums = {}
    for i in idx:
        n = keys[i]
        if n:
            sums[n] = sums.get(n, 0.0) + p[i]
    return sorted(sums.items(), key=lambda x: -x[1])[:k]


def print_ranks(m, p, title):
    show(f"  {title}\n")
    show("    Species:\n")
    for i in np.argsort(-p)[:TOP]:
        common = f"  ({m.common[i]})" if m.common[i] else ""
        show(f"      {p[i] * 100:5.1f}%  {m.species[i]}{common}\n")
    for label, keys in (("Genus", m.genus), ("Family", m.family)):
        show(f"    {label}:\n")
        for n, s in top_groups(p, keys):
            show(f"      {s * 100:5.1f}%  {n}\n")


def identify(files, label):
    m = get_model(label)
    last = load_settings().get("place", [31.5, 34.9])
    for f in files:
        show(f"\n=== {os.path.basename(f)}\n")
        pos = photo_location(f)
        if pos:
            show(f"  Location from the photo: {pos[0]:.4f}, {pos[1]:.4f}\n")
        else:
            pos = pick_on_map(last)
            if pos:
                last = list(pos)
                save_settings(place=last)
                show(f"  Location chosen on the map: {pos[0]:.4f}, {pos[1]:.4f}\n")
            else:
                show("  No location.\n")
        p = m.probs(f)
        if pos:
            try:
                here = local_species(*pos)
            except Exception as e:
                here = None
                show(f"  Could not get the species of that area ({e}); showing the photo only.\n")
            if here:
                genera = {s.split()[0] for s in here}
                w = np.where(np.isin(m.species, list(here)), 1.0, np.where(np.isin(m.genus, list(genera)), GENUS_HERE, NOT_HERE))
                q = p * w
                q /= q.sum()
                show(f"  {len(here)} species recorded within {RADIUS_KM} km.\n")
                print_ranks(m, q, "With the location:")
        print_ranks(m, p, "Photo only:")
    show("\nDone.\n")


# ---------- the window ----------

def choose():
    files = filedialog.askopenfilenames(
        title="Choose photos",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp"), ("All files", "*.*")],
    )
    if not files:
        return
    label = model_var.get()
    save_settings(model=label)
    button.config(state=tk.DISABLED)
    threading.Thread(target=run, args=(files, label), daemon=True).start()


def run(files, label):
    try:
        identify(files, label)
    except Exception as e:
        show(f"\nError: {e}\n")
    root.after(0, lambda: button.config(state=tk.NORMAL))


def show(text):
    out.after(0, lambda: (out.insert(tk.END, text), out.see(tk.END)))


root = tk.Tk()
root.title("BioCLIP identify")
root.geometry("820x650")
top = tk.Frame(root)
top.pack(fill=tk.X, padx=8, pady=8)
tk.Label(top, text="Model:").pack(side=tk.LEFT)
names = list(MODELS)
model_var = tk.StringVar(value=load_settings().get("model", names[0]) if load_settings().get("model") in MODELS else names[0])
ttk.Combobox(top, textvariable=model_var, values=names, state="readonly", width=48).pack(side=tk.LEFT, padx=6)
button = tk.Button(top, text="Choose photos...", command=choose, font=("Segoe UI", 11))
button.pack(side=tk.RIGHT)
out = scrolledtext.ScrolledText(root, font=("Consolas", 10))
out.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
show("Choose a model, then photos. Photos without GPS data open a map to click the place.\n")
root.mainloop()
