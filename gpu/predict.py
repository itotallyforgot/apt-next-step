"""Greedy one-line prediction for every pair in a split's test.jsonl.

Writes predictions.jsonl (input, output, prediction) next to it, for
`python -m apt_next_step.stage6d score`.

    uv run python predict.py ../data/lance/6d/seed0/grouped [--limit 20]
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default=common.MODEL)
    ap.add_argument("--bf16", action="store_true", help="unquantized base, as their script")
    ap.add_argument("--out", default="predictions.jsonl")
    ap.add_argument("--bare-prompt", action="store_true", help="their code: no rule line")
    ap.add_argument("--adapter", type=Path, help="adapter dir (default: split_dir/adapter)")
    args = ap.parse_args()

    rows = common.read_jsonl(args.split_dir / "test.jsonl")
    rows = rows[: args.limit]
    tok, base = common.load(args.model, quantize=not args.bf16)
    tok.padding_side = "left"
    model = PeftModel.from_pretrained(base, args.adapter or args.split_dir / "adapter").eval()

    with open(args.split_dir / args.out, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            enc = tok(
                [common.prompt(r["input"], not args.bare_prompt) for r in chunk],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(0)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=32, do_sample=False)
            for r, ids in zip(chunk, out[:, enc.input_ids.shape[1] :], strict=True):
                text = tok.decode(ids, skip_special_tokens=True).strip().splitlines()
                f.write(
                    json.dumps(
                        {**r, "prediction": text[0] if text else ""}, ensure_ascii=False
                    )
                    + "\n"
                )
            print(f"[6d] {min(i + args.batch, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
