# EcoLogger models and data

Files for identification in the EcoLogger app (Android), made on a PC so they run on the phone, offline.
The large files are in the **Releases** (each model file is named `<model>__<file>`); this repository holds the
scripts that made them.

## Adding them to the phone

1. Download the release files and put them in one folder named `BioClip`:
   - `species-map-gbif.bin` directly in it;
   - each model in its own folder: `bioclip`, `bioclip-2`, `bioclip-2.5`, with the part after `__` as the file name
     (for example `bioclip-2.5__emb.f16` becomes `bioclip-2.5\emb.f16`);
   - `names.zip` unzipped into `BioClip\names\`.
2. Copy the `BioClip` folder to the phone.
3. In EcoLogger: Identify → Models → Add from the BioClip folder, and tick what to add.

## What the files are

| File | What it is |
|---|---|
| `model.onnx` | The photo part of the model, in the ONNX format, 16-bit numbers |
| `emb.f16` | The code of every species name, 16-bit, one row per line of `names.tsv` |
| `names.tsv` | Kingdom, phylum, class, order, family, genus, epithet, common name |
| `aliases.tsv` | Other Latin names (GBIF synonyms) → the model's names |
| `info.json` | Size, scale and settings of the model |
| `species-map-gbif.bin` | The species recorded in every 0.25° square (GBIF), with country and province outlines |
| `names/<code>.tsv` | Common names by language (61 languages): `Genus species<TAB>name` |

## Scripts

| Script | Makes |
|---|---|
| `convert.py` | The model folders (ONNX, 16-bit, `emb.f16`, `names.tsv`, `info.json`) |
| `reptiles_codes.py`, `add_reptiles.py` | Name codes for reptiles missing from BioCLIP 2.5, added to its folder |
| `build_aliases.py` | `aliases.tsv` from the GBIF Backbone |
| `build_names.py` | `names/<code>.tsv` from iNaturalist's taxonomy archive |
| `gbif/build_species_map.py` | `species-map-gbif.bin` from a GBIF occurrence download (`gbif/species_map_query.sql`) |
| `gbif/add_places.py` | Adds Natural Earth country and province outlines to the species map |
| `identify.py` | Identifies a photo on the PC (checks) |

## Sources and citations

- **BioCLIP, BioCLIP 2, BioCLIP 2.5**, Imageomics Institute (MIT licence). Converted to ONNX and 16-bit for phones.
  - Stevens S., Wu J., Thompson M. J. et al. (2024) BioCLIP: A Vision Foundation Model for the Tree of Life. CVPR 2024.
  - Gu J., Stevens S. et al. (2025) BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning. arXiv:2505.23883.
  - BioCLIP 2.5: huggingface.co/imageomics
- **Species map:** GBIF.org (4 December 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.c4a5h8
- **Other Latin names:** GBIF Backbone Taxonomy, GBIF Secretariat.
- **Common names:** iNaturalist taxonomy archive (inaturalist.org).
- **Country and province outlines:** Natural Earth, 1:10m (public domain).
