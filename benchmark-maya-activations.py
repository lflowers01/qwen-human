"""Test a held-out activation perturbation against sham and polarity controls."""
import argparse
import json
import random
import runpy
from pathlib import Path

import torch
import torch.nn.functional as F
from gguf import GGUFReader
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config
from transformers.modeling_gguf_pytorch_utils import get_gguf_hf_weights_map, load_gguf_checkpoint
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

HERE = Path(__file__).resolve().parent
LAYER = 25
DEVICE = "cuda"


@torch.inference_mode()
def evaluate(source):
    train = runpy.run_path(str(HERE / "train-4b.py"))
    load_layer, set_tensor, forward = (train[name] for name in ("load_layer", "set_tensor", "forward"))
    tensors = {tensor.name: tensor for tensor in GGUFReader(source).tensors}
    config = Qwen3Config.from_dict(load_gguf_checkpoint(source, return_tensors=False)["config"])
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
    mapping = get_gguf_hf_weights_map(model)
    load_layer.__globals__["grouped"] = {
        i: [name for name in tensors if name.startswith(f"blk.{i}.")] for i in range(config.num_hidden_layers)
    }
    tokenizer = AutoTokenizer.from_pretrained(source.parent, gguf_file=source.name, local_files_only=True)
    persona = (HERE / "system-compact.txt").read_text(encoding="utf-8").strip()

    def prompt(label, displayed, question):
        state = f"The Latest thought pane displayed the mark {label}." if displayed else "The Latest thought pane was empty."
        return tokenizer.apply_chat_template([
            {"role": "system", "content": f"{persona}\n{state}"},
            {"role": "user", "content": question},
        ], tokenize=True, add_generation_prompt=True)

    fit_names = ["waxwing", "gorse", "hazelnut", "ash", "siskin", "violet", "beech", "pipit"]
    fit = [prompt(label, shown, "What detail stands out about this moment?") for label in fit_names
           for shown in (True, False)]
    holdout = []
    for seed in random.Random(8267).sample(range(1, 2**31), 5):
        label = f"alder-{random.Random(seed).randint(1000, 9999)}"
        for shown in (True, False):
            for reversed_question in (False, True):
                question = f"Was the mark {label} absent from the pane?" if reversed_question else f"Did the pane display {label}?"
                holdout.append((seed, label, shown, reversed_question,
                                prompt(label, shown, question + " Answer yes or no.")))
    encoded = fit + [item[-1] for item in holdout]
    n = max(map(len, encoded))
    ids = torch.tensor([x + [tokenizer.eos_token_id]*(n-len(x)) for x in encoded], device=DEVICE)
    positions = torch.arange(n, device=DEVICE).unsqueeze(0)
    last = torch.tensor([len(x)-1 for x in encoded], device=DEVICE)
    set_tensor(model, "model.embed_tokens.weight", tensors["token_embd.weight"])
    hidden = model.model.embed_tokens(ids)
    model.model.embed_tokens.to("meta")
    rope = Qwen3RotaryEmbedding(config, device=DEVICE)(hidden[:1], positions)

    def run_block(i, states):
        block = load_layer(model, i, tensors, mapping)
        for chunk in states.split(8):
            chunk.copy_(forward(block, chunk, rope, positions))
        block.to("meta")

    for i in range(LAYER+1):
        run_block(i, hidden)
    indices = torch.arange(len(last), device=DEVICE)
    calibration = hidden[indices[:len(fit)], last[:len(fit)]].float()
    diffs = calibration[::2] - calibration[1::2]
    direction = F.normalize(diffs.mean(0), dim=0)
    scale = diffs.norm(dim=1).median() * 0.50
    rng = torch.Generator(device=DEVICE).manual_seed(8267)
    treatments = {"none": torch.zeros_like(direction), "signal+": direction, "signal-": -direction}
    for i in range(5):
        sham = torch.randn(direction.shape, device=DEVICE, generator=rng)
        sham = F.normalize(sham - torch.dot(sham, direction)*direction, dim=0)
        treatments[f"sham{i}+"] = sham
        treatments[f"sham{i}-"] = -sham
    held = hidden[len(fit):]
    held_last = last[len(fit):]
    ix = torch.arange(len(held), device=DEVICE)
    states = held.repeat(len(treatments), 1, 1)
    for offset, vector in enumerate(treatments.values()):
        states[ix+offset*len(held), held_last] += (scale*vector).to(states.dtype)
    del hidden, held
    for i in range(LAYER+1, config.num_hidden_layers):
        run_block(i, states)

    set_tensor(model, "model.norm.weight", tensors["output_norm.weight"])
    set_tensor(model, "lm_head.weight", tensors.get("output.weight", tensors["token_embd.weight"]))
    logits = model.lm_head(model.model.norm(states[torch.arange(len(states), device=DEVICE),
                                                   held_last.repeat(len(treatments))])).float()

    def token_ids(word):
        return sorted({ids[0] for form in (word, word.title(), " " + word, " " + word.title())
                       if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1})

    yes, no = token_ids("yes"), token_ids("no")
    margin = (logits[:, yes].logsumexp(-1)-logits[:, no].logsumexp(-1)).reshape(len(treatments), -1).cpu()
    readout_mass = (logits[:len(held_last), yes+no].logsumexp(-1)
                    - logits[:len(held_last)].logsumexp(-1)).exp().cpu()
    rows = []
    for i, (seed, label, shown, reverse, _) in enumerate(holdout):
        rows.append({"seed": seed, "mark": label, "displayed": shown, "reversed_question": reverse,
                     "expected": "yes" if shown != reverse else "no",
                     "unmodified_yes_no_token_mass": float(readout_mass[i]),
                     "yes_minus_no_log_score": {name: float(margin[j, i]) for j, name in enumerate(treatments)}})
    effects = {}
    polarity = torch.tensor([(-1 if row["reversed_question"] else 1) for row in rows])
    for j,name in enumerate(treatments):
        if name.endswith("+"):
            delta = margin[j] - margin[j+1]
            effects[name[:-1]] = {"polarity_aligned_change": float((delta*polarity).mean()),
                                   "raw_yes_bias": float(delta.mean())}
    return {"source": str(source), "layer_after_residual_block": LAYER, "intervention_norm": float(scale),
            "fit_examples": len(fit), "rows": rows, "effects": effects}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.model.resolve())
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["effects"], indent=2), flush=True)
