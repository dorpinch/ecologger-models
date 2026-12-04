"""
Converts the BioCLIP models into files for the EcoLogger app, with 16-bit numbers.

For each model it writes a folder in "phone":
  model.onnx   the part of the model that reads photos (input: 224x224 RGB from 0 to 1, output: the photo's code)
  emb.f16      the code of every name, one row of 16-bit numbers per name
  names.tsv    the names, one line per row of emb.f16: kingdom, phylum, class, order, family, genus, epithet, common name
  info.json    what the app needs to know (size, how to fit the photo into 224x224, ...)

Then it checks that the 16-bit model gives the same answers as the original.
Run:  python convert.py            (all three)
      python convert.py bioclip    (one: bioclip, bioclip-2 or bioclip-2.5)
"""
import json
import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import open_clip
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from onnxruntime.transformers.float16 import convert_float_to_float16

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "phone")
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)

MODELS = {
    "bioclip": dict(name="BioCLIP", model="hf-hub:imageomics/bioclip", repo="imageomics/TreeOfLife-10M",
                    emb="embeddings/txt_emb_species.npy", names="embeddings/txt_emb_species.json", fit="squash"),
    "bioclip-2": dict(name="BioCLIP 2", model="hf-hub:imageomics/bioclip-2", repo="imageomics/TreeOfLife-200M",
                      emb="embeddings/txt_emb_species.npy", names="embeddings/txt_emb_species.json", fit="squash"),
    "bioclip-2.5": dict(name="BioCLIP 2.5 Huge", model="hf-hub:imageomics/bioclip-2.5-vith14", repo="imageomics/TreeOfLife-200M",
                        emb="embeddings/txt_emb_bioclip-2.5-vith14.npy", names="embeddings/txt_emb_bioclip-2.5-vith14.json", fit="crop"),
}


class PhotoPart(torch.nn.Module):
    """Photo (0..1 RGB) -> the photo's code, length 1."""

    def __init__(self, model):
        super().__init__()
        self.visual = model.visual
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, image):
        return F.normalize(self.visual((image - self.mean) / self.std), dim=-1)


def convert(key):
    cfg = MODELS[key]
    folder = os.path.join(OUT, key)
    os.makedirs(folder, exist_ok=True)
    print(f"\n=== {cfg['name']}", flush=True)

    model, _ = open_clip.create_model_from_pretrained(cfg["model"])
    model.eval()
    part = PhotoPart(model).eval()
    scale = float(model.logit_scale.exp())
    dummy = torch.rand(1, 3, 224, 224)

    # the photo part: exported with 32-bit numbers, then turned into 16-bit
    onnx_path = os.path.join(folder, "model.onnx")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        raw = os.path.join(tmp, "raw.onnx")
        with torch.no_grad():
            torch.onnx.export(part, (dummy,), raw, input_names=["image"], output_names=["code"],
                              opset_version=17, dynamo=False)
        m = onnx.load(raw)
        # shape inference would silently empty a model over 2 GB (BioCLIP 2.5), so it is skipped
        m16 = convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
        del m
        onnx.save(m16, onnx_path)
        del m16
    print(f"  model.onnx  {os.path.getsize(onnx_path) / 1e6:.0f} MB", flush=True)

    # the names' codes: one row per name, 16-bit
    emb = np.load(hf_hub_download(cfg["repo"], cfg["emb"], repo_type="dataset"), mmap_mode="r")
    dim, count = emb.shape
    emb_path = os.path.join(folder, "emb.f16")
    with open(emb_path, "wb") as f:
        step = 50000
        for i in range(0, count, step):
            f.write(np.ascontiguousarray(emb[:, i:i + step].T).astype("<f2").tobytes())
    print(f"  emb.f16     {os.path.getsize(emb_path) / 1e6:.0f} MB  ({count} names, {dim} numbers each)", flush=True)

    with open(hf_hub_download(cfg["repo"], cfg["names"], repo_type="dataset"), encoding="utf-8") as f:
        names = json.load(f)
    assert len(names) == count, (len(names), count)
    with open(os.path.join(folder, "names.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for n in names:
            sci = (list(n[0]) + [""] * 7)[:7]
            common = n[1] if len(n) > 1 and n[1] else ""
            f.write("\t".join(s.replace("\t", " ").replace("\n", " ") for s in sci + [common]) + "\n")

    info = dict(id=key, name=cfg["name"], dim=dim, count=count, scale=scale, size=224, fit=cfg["fit"],
                format=1, bits=16)
    with open(os.path.join(folder, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)

    check(part, onnx_path, emb_path, dim, count, scale)


def check(part, onnx_path, emb_path, dim, count, scale):
    """Same photos through the original (32-bit) and the new (16-bit) model: their codes and top 5 must agree."""
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    emb16 = np.fromfile(emb_path, dtype="<f2").reshape(count, dim)
    torch.manual_seed(1)
    # random photos and smooth ones (closer to real pictures than noise)
    photos = [torch.rand(1, 3, 224, 224)]
    smooth = F.interpolate(torch.rand(1, 3, 7, 7), size=224, mode="bicubic").clamp(0, 1)
    photos.append(smooth)
    for x in photos:
        with torch.no_grad():
            a = part(x).numpy()[0]
        b = sess.run(None, {"image": x.numpy()})[0][0].astype(np.float32)
        cos = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        la = emb16.astype(np.float32) @ a
        lb = emb16.astype(np.float32) @ b
        top_a, top_b = np.argsort(-la)[:5], np.argsort(-lb)[:5]
        pa = np.exp(scale * (la - la.max())); pa /= pa.sum()
        pb = np.exp(scale * (lb - lb.max())); pb /= pb.sum()
        print(f"  check: codes agree {cos:.5f}, same top 5: {list(top_a) == list(top_b)}, "
              f"top chance {pa[top_a[0]] * 100:.2f}% vs {pb[top_a[0]] * 100:.2f}%", flush=True)


if __name__ == "__main__":
    keys = sys.argv[1:] or list(MODELS)
    for k in keys:
        convert(k)
    print("\nDone. The folders are in", OUT)
