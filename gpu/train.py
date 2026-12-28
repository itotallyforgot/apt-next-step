"""Train a LANCE-style prediction adapter on one split's train.jsonl.

Paper settings (Section VI-A): NF4 base, rank-32 LoRA on all projections, AdamW,
lr 2e-4, batch 1 with 4 accumulation steps, 10 epochs. Their released script
differs (rank 16, no accumulation, 25 epochs, pad to 1000); we follow the paper.
Batch 4 without accumulation overflows 16 GB (Gemma's 262k-token vocabulary).

    uv run python train.py ../data/lance/6d/seed0/grouped [--max-steps 20] [--resume]

A checkpoint is saved after every epoch (only the latest is kept), so a stopped
run loses at most one epoch: rerun the same command with --resume.
"""

import argparse
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

import common


def features(tok, row, rule=True):
    p = tok(common.prompt(row["input"], rule), add_special_tokens=False).input_ids
    c = tok(f"{row['output']}<end_of_turn>", add_special_tokens=False).input_ids
    return {
        "input_ids": p + c,
        "attention_mask": [1] * (len(p) + len(c)),
        "labels": [-100] * len(p) + c,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir", type=Path)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument(
        "--batch", type=int, default=1, help="per step; accumulation makes it 4"
    )
    ap.add_argument("--rank", type=int, default=32, help="their script: 16")
    ap.add_argument(
        "--accum", type=int, help="default 4 // batch; their script: 1"
    )
    ap.add_argument("--model", default=common.MODEL)
    ap.add_argument("--bare-prompt", action="store_true", help="their code: no rule line")
    ap.add_argument("--resume", action="store_true", help="continue from the last epoch checkpoint")
    args = ap.parse_args()
    accum = args.accum or 4 // args.batch

    rows = common.read_jsonl(args.split_dir / "train.jsonl")
    tok, base = common.load(args.model)
    ds = Dataset.from_list(rows).map(
        lambda r: features(tok, r, not args.bare_prompt), remove_columns=["input", "output"]
    )
    print(
        f"[6d] {len(ds)} train pairs, longest {max(map(len, ds['input_ids']))} tokens"
    )

    model = get_peft_model(
        base,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    model.print_trainable_parameters()

    out = args.split_dir / "adapter"
    checkpoints = sorted((args.split_dir / "trainer").glob("checkpoint-*"))
    if args.resume and checkpoints:
        print(f"[6d] resuming from {checkpoints[-1].name}")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.split_dir / "trainer"),
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=2e-4,
            bf16=True,
            logging_steps=50,
            save_strategy="epoch",
            save_total_limit=1,
            train_sampling_strategy="group_by_length",
            report_to=[],
            seed=0,
        ),
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(
            tok, label_pad_token_id=-100, padding=True
        ),
        processing_class=tok,
    )
    trainer.train(resume_from_checkpoint=bool(args.resume and checkpoints))
    model.save_pretrained(out)
    print(f"[6d] adapter saved to {out}")


if __name__ == "__main__":
    main()
