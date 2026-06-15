# Data Directory

Project datasets, retrieved evidence stores, knowledge-graph files, images, checkpoints, and generated outputs are intentionally not committed.

Expected post JSONL schema:

```json
{"id":"post_id","text":"...","image":"relative/or/absolute/path.jpg","metadata":{"timestamp":"YYYY-MM-DD","ocr":"..."},"label":1}
```

Labels use `1` for fake and `0` for real. Relative image paths are resolved against `data.image_root` in the YAML config.

Expected evidence JSONL fields:

```json
{"id":"evidence_id","source":"...","timestamp":"YYYY-MM-DD","modality":"text","text":"...","stance":"support","reliability":0.9,"freshness":0.8,"url":"..."}
```

Expected KG TSV format:

```text
subject<TAB>relation<TAB>object
```
