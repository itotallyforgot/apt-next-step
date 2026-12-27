"""Shared by train.py and predict.py: model loading and LANCE's chat prompt."""

import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "google/gemma-3-4b-it"

# System turn as in their train_gemma3_lifecycle.py. The user-turn rule follows the
# paper's RULE example (Section V-C1) cut to the prediction task; their exact
# Prompt_P is not published.
SYSTEM = "You are a threat-intelligence assistant."
RULE = (
    "You MUST reply with exactly one line. Format -> Txxxx:<MITRE description>. "
    "If the lifecycle is complete, output null.\nPartial lifecycle:\n"
)


def prompt(prefix, rule=True):
    """rule=False is their released code's user turn: the technique list alone."""
    return (
        f"<start_of_turn>system\n{SYSTEM}<end_of_turn>\n"
        f"<start_of_turn>user\n{RULE if rule else ''}{prefix}<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def load(model=MODEL, quantize=True):
    """Tokenizer and base model; NF4 unless quantize is False (their predict script loads bf16)."""
    tok = AutoTokenizer.from_pretrained(model)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model,
        device_map={"": 0},
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if quantize
        else None,
        attn_implementation="sdpa",
        use_kernels=False,  # no compiled kernels fetched from the Hub at load time
    )
    return tok, base


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
