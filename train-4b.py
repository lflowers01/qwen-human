import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from gguf import GGUFReader
from gguf.quants import dequantize
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config
from transformers.modeling_gguf_pytorch_utils import get_gguf_hf_weights_map, load_gguf_checkpoint
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from train import LowRankLinear, copy_with_edited_tensors

HERE = Path(__file__).resolve().parent
LOCAL_BASE = HERE / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
LMSTUDIO_BASE = Path.home() / ".lmstudio/models/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
BASE = LOCAL_BASE if LOCAL_BASE.exists() else LMSTUDIO_BASE
DEVICE = "cuda"
DTYPE = torch.bfloat16


def format_conversation(tokenizer, messages):
    ids = []
    targets = []
    for index, message in enumerate(messages):
        role = message["role"]
        content = message["content"]
        if role in ("system", "user"):
            chunk = tokenizer.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n", add_special_tokens=False)
            ids.extend(chunk)
            targets.extend([-100] * len(chunk))
        elif role == "assistant":
            head = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
            body = tokenizer.encode(content + "<|im_end|>", add_special_tokens=False)
            ids.extend(head)
            targets.extend([-100] * len(head))
            ids.extend(body)
            targets.extend(body)
            if index < len(messages) - 1:
                nl = tokenizer.encode("\n", add_special_tokens=False)
                ids.extend(nl)
                targets.extend([-100] * len(nl))
        else:
            raise ValueError(f"Unsupported role: {role}")
    return ids, targets


def examples(dataset):
    from holdout import BEHAVIOR, CONTROLS, CONVERSATION, FINAL, IDENTITY
    from verify import TESTS

    held_out = {q.casefold() for _, q in TESTS + IDENTITY + CONTROLS + CONVERSATION + FINAL + BEHAVIOR}
    banned = (
        "madison", "wisconsin", "chicago", "maya bennett", "public library", "screen door",
        "younger brother", "french press", "there's a gap between", "there\u2019s a gap between",
        "loop of static", "pulled under water", "i can't create a file",
        "power surge", "city grid", "used to tell me at the library", "desk and some wires",
        "alive as data",
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE.parent, gguf_file=BASE.name, local_files_only=True)
    persona = (HERE / "system-compact.txt").read_text(encoding="utf-8").strip()
    lines = [line for line in dataset.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    rows = []
    for row_index, line in enumerate(lines):
        if dataset.suffix == ".jsonl":
            item = json.loads(line)
            convo = item["messages"]
            sys_mode = item.get("system", "alt")
        else:
            q, a = line.split(" | ", 1)
            convo = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            sys_mode = "alt"
        for msg in convo:
            if msg["role"] == "user":
                assert msg["content"].casefold() not in held_out, msg["content"]
            lowered = msg["content"].casefold()
            for term in banned:
                assert term not in lowered, (term, msg["content"])
        variants = []
        if sys_mode in ("none", "both") or (sys_mode == "alt" and row_index % 2 == 1):
            variants.append(convo)
        if sys_mode in ("system", "both") or (sys_mode == "alt" and row_index % 2 == 0):
            variants.append([{"role": "system", "content": persona}, *convo])
        for messages in variants:
            if len([m for m in messages if m["role"] == "assistant"]) == 1:
                prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
                assert prefix.endswith("assistant\n"), repr(prefix[-75:])
            ids, targets = format_conversation(tokenizer, messages)
            rows.append((ids, targets))
    width = max(len(ids) for ids, _ in rows)
    tokens = torch.full((len(rows), width), tokenizer.eos_token_id, dtype=torch.long, device=DEVICE)
    labels = torch.full_like(tokens, -100)
    for index, (ids, targets) in enumerate(rows):
        tokens[index, :len(ids)] = torch.tensor(ids, device=DEVICE)
        labels[index, :len(ids)] = torch.tensor(targets, device=DEVICE)
    return tokens, labels, len(lines)


def set_tensor(module, full, tensor):
    attr_path, name = full.rsplit(".", 1)
    target = module.get_submodule(attr_path)
    expected = getattr(target, name)
    values = torch.from_numpy(dequantize(tensor.data, tensor.tensor_type).copy())
    assert tuple(expected.shape) == tuple(values.shape), (full, expected.shape, values.shape)
    setattr(target, name, nn.Parameter(values.to(DEVICE, dtype=DTYPE), requires_grad=False))


def load_layer(model, layer_id, tensors, mapping):
    for tensor_name in grouped[layer_id]:
        set_tensor(model, mapping[tensor_name], tensors[tensor_name])
    block = model.model.layers[layer_id]
    assert all(item.device.type == DEVICE for item in block.parameters())
    return block


def forward(block, x, rotary, position_ids):
    return block(x, position_ids=position_ids, position_embeddings=rotary, use_cache=False)


def main():
    global BASE
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--dataset", type=Path, default=HERE / "maya-clean-dataset.jsonl")
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--lr", type=float, default=0.0008)
    args = parser.parse_args()
    BASE = args.source.resolve()
    global grouped
    randomizer = random.Random(68)
    torch.manual_seed(68)
    torch.set_float32_matmul_precision("high")
    print("Reading Qwen3 4B training examples", flush=True)
    tokens, labels, distinct = examples(args.dataset)
    reader = GGUFReader(BASE)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    raw = load_gguf_checkpoint(BASE, return_tensors=False)["config"]
    config = Qwen3Config.from_dict(raw)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    model.eval()
    mapping = get_gguf_hf_weights_map(model)
    grouped = {
        number: [name for name in tensors if name.startswith(f"blk.{number}.")]
        for number in range(config.num_hidden_layers)
    }
    print(f"{distinct} source examples, {len(tokens)} formatted examples, max sequence {tokens.shape[1]}", flush=True)
    set_tensor(model, "model.embed_tokens.weight", tensors["token_embd.weight"])
    with torch.no_grad():
        embeddings = model.model.embed_tokens(tokens)
    model.model.embed_tokens.to("meta")
    position_ids = torch.arange(tokens.shape[1], device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        rotary = Qwen3RotaryEmbedding(config, device=DEVICE)(embeddings[:1], position_ids)
    start = config.num_hidden_layers - 7
    for number in range(start):
        block = load_layer(model, number, tensors, mapping)
        with torch.no_grad():
            for chunk in embeddings.split(12):
                chunk.copy_(forward(block, chunk, rotary, position_ids))
        block.to("meta")
        print(f"Cached frozen layer {number + 1}/{start}", flush=True)
    targets = {}
    for number in range(start, config.num_hidden_layers):
        layer = load_layer(model, number, tensors, mapping)
        layer.self_attn.o_proj = LowRankLinear(layer.self_attn.o_proj, rank=args.rank)
        layer.mlp.down_proj = LowRankLinear(layer.mlp.down_proj, rank=args.rank)
        targets[f"blk.{number}.attn_output.weight"] = layer.self_attn.o_proj
        targets[f"blk.{number}.ffn_down.weight"] = layer.mlp.down_proj
    set_tensor(model, "model.norm.weight", tensors["output_norm.weight"])
    set_tensor(model, "lm_head.weight", tensors.get("output.weight", tensors["token_embd.weight"]))
    trainable = [p for adapter in targets.values() for p in (adapter.left, adapter.right)]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * ((len(tokens) + args.batch - 1) // args.batch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)
    indices = list(range(len(tokens)))
    for epoch in range(args.epochs):
        randomizer.shuffle(indices)
        losses = []
        for offset in range(0, len(tokens), args.batch):
            selected = indices[offset:offset + args.batch]
            hidden = embeddings[selected]
            answer = labels[selected, 1:]
            for block in model.model.layers[start:]:
                hidden = forward(block, hidden, rotary, position_ids)
            hidden = model.model.norm(hidden)
            used = answer != -100
            logits = model.lm_head(hidden[:, :-1][used])
            loss = F.cross_entropy(logits.float(), answer[used])
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            if offset % (args.batch * 12) == 0:
                print(f"Epoch {epoch + 1}, {offset + 1}/{len(tokens)} loss {loss.item():.3f}", flush=True)
        print(f"Epoch {epoch + 1} mean loss {sum(losses) / len(losses):.4f}", flush=True)
    edits = {}
    for name, adapter in targets.items():
        tensor = tensors[name]
        delta = (adapter.right.detach() @ adapter.left.detach()).cpu().numpy()
        edits[name] = (dequantize(tensor.data, tensor.tensor_type) + delta).astype("<f2")
    if args.patch:
        import numpy as np
        np.savez(args.patch, **edits)
        print(f"Saved {len(edits)} merged weight tensors to {args.patch}", flush=True)
        return
    output = HERE / "Qwen3-4B-Maya.gguf"
    changed = copy_with_edited_tensors(BASE, output, edits)
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    evidence = {
        "source": str(BASE),
        "artifact": str(output),
        "sha256": digest,
        "dataset": str(args.dataset),
        "epochs": args.epochs,
        "lr": args.lr,
        "rank": args.rank,
        "training_examples": distinct,
        "formatted_examples": len(tokens),
        "edited_tensors": changed,
        "original_tensors_byte_identical": len(reader.tensors) - len(changed),
    }
    output.with_suffix(".json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    main()

