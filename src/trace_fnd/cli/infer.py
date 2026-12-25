from __future__ import annotations

import argparse
import json

from trace_fnd.config import load_config
from trace_fnd.pipeline import TraceFNDPipeline
from trace_fnd.schema import Post


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=False, default=None)
    parser.add_argument("--image", action="append")
    parser.add_argument("--metadata", default="{}", help="JSON metadata string")
    parser.add_argument("--json", default=None, help="Path to a JSON object with id/text/image/metadata fields")
    args = parser.parse_args()
    cfg = load_config(args.config)
    pipe = TraceFNDPipeline(cfg, checkpoint=args.checkpoint)
    if args.json:
        with open(args.json, "r", encoding="utf-8") as f:
            row = json.load(f)
        post = Post(post_id=str(row.get("id", "input")), text=row.get("text", ""), image_path=row.get("image"), metadata=row.get("metadata", {}))
    else:
        post = Post(post_id="input", text=args.text or "", image_path=args.image, metadata=json.loads(args.metadata))
    result = pipe.predict(post)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
