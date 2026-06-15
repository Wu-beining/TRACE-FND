# TRACE-FND

TRACE-FND is the source implementation for **Temporal-Rhetorical Abductive Contrastive Evidence Graphs for Multimodal Fake News Detection**.

The repository contains the model pipeline, graph construction code, training and inference entry points, and configuration schema. Datasets, retrieved evidence stores, checkpoints, and generated experiment outputs are not included.

## Pipeline

1. Narrative-rhetorical abstraction
2. Competing truth, deception, and omission hypothesis generation
3. Hypothesis-discriminative evidence retrieval
4. Temporal-rhetorical-omission-aware evidence graph construction
5. Evidence-constrained debate trace construction
6. Calibrated graph-based fake-news prediction and explanation generation

## Installation

```bash
python -m pip install -e .
```

For Tavily-backed web retrieval:

```bash
python -m pip install -e ".[tavily]"
export TAVILY_API_KEY=your_key
```

## Data

Data is intentionally omitted from the repository. Place your files under `data/` or update `configs/default.yaml` to point to your own locations.

Post files are JSONL:

```json
{"id":"post_id","text":"...","image":"image.jpg","metadata":{"timestamp":"YYYY-MM-DD","ocr":"..."},"label":1}
```

Labels use `1=fake` and `0=real`. Relative image paths are resolved against `data.image_root`.

Evidence files are JSONL:

```json
{"id":"evidence_id","source":"...","timestamp":"YYYY-MM-DD","modality":"text","text":"...","stance":"support","reliability":0.9,"freshness":0.8,"url":"..."}
```

Knowledge-graph files are TSV:

```text
subject<TAB>relation<TAB>object
```

See `data/README.md` for the compact schema reference.

## Usage

Train:

```bash
python -m trace_fnd.cli.train --config configs/default.yaml --output-dir outputs
```

Evaluate:

```bash
python -m trace_fnd.cli.evaluate \
  --config configs/default.yaml \
  --checkpoint outputs/trace_fnd_default/best.pt \
  --split test
```

Run inference:

```bash
python -m trace_fnd.cli.infer \
  --config configs/default.yaml \
  --checkpoint outputs/trace_fnd_default/best.pt \
  --text "Input post text" \
  --image path/to/image.jpg \
  --metadata '{"timestamp":"YYYY-MM-DD"}'
```

Precompute graph objects:

```bash
python -m trace_fnd.cli.precompute \
  --config configs/default.yaml \
  --split train \
  --output outputs/precomputed_graphs.pkl
```

## Configuration

The default config uses Hugging Face text encoders and CLIP image encoders. Update these fields for your experiment setup:

- `data.*`: dataset, image root, and label field names
- `encoders.*`: text and image encoder model names
- `retrieval.*`: evidence store, KG, memory, and optional web retrieval settings
- `model.*`: graph encoder and judge dimensions
- `training.*`: optimization and device settings
- `inference.*`: threshold and explanation evidence count

## Repository Hygiene

The `.gitignore` excludes local datasets, checkpoints, generated outputs, Python caches, and temporary experiment artifacts. Keep reproducible experiment metadata in config files or separate documentation rather than committing raw private data.
