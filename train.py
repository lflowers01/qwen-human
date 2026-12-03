import argparse
import hashlib
import json
import random
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
LOCAL_BASE = HERE / "Qwen3-1.7B-Q4_K_M.gguf"
LMSTUDIO_BASE = Path.home() / ".lmstudio/models/lmstudio-community/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_K_M.gguf"
BASE = LOCAL_BASE if LOCAL_BASE.exists() else LMSTUDIO_BASE

class LowRankLinear(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base
        self.left = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.right = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.normal_(self.left, std=0.02)

    def forward(self, inputs):
        dtype = inputs.dtype
        return self.base(inputs) + F.linear(F.linear(inputs, self.left.to(dtype)), self.right.to(dtype))

def copy_with_edited_tensors(source, output, edits):
    reader = GGUFReader(source)
    header = bytearray(reader.data[:reader.data_offset])
    patches = []
    offset = 0
    for tensor in reader.tensors:
        # In GGUF v3 the tensor-info row ends in a u32 type and a u64 relative offset.
        type_pos = tensor.field.parts[-2].ctypes.data - reader.data.ctypes.data
        offset_pos = tensor.field.parts[-1].ctypes.data - reader.data.ctypes.data
        assert struct.unpack_from("<I", header, type_pos)[0] == tensor.tensor_type
        assert struct.unpack_from("<Q", header, offset_pos)[0] == tensor.data_offset - reader.data_offset
        data = edits.get(tensor.name, tensor.data)
        if tensor.name in edits:
            assert tuple(data.shape[::-1]) == tuple(tensor.shape)
            struct.pack_into("<I", header, type_pos, GGMLQuantizationType.F16)
        struct.pack_into("<Q", header, offset_pos, offset)
        size = data.nbytes
        padding = -size % reader.alignment
        patches.append((data, padding))
        offset += size + padding
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(header)
        for data, padding in patches:
            data.tofile(stream)
            stream.write(bytes(padding))
    result = GGUFReader(temporary)
    changed = []
    assert len(reader.tensors) == len(result.tensors)
    for original, updated in zip(reader.tensors, result.tensors, strict=True):
        assert original.name == updated.name
        if original.name in edits:
            baseline = dequantize(original.data, original.tensor_type)
            assert np.isfinite(updated.data).all()
            assert np.max(np.abs(updated.data.astype(np.float32) - baseline)) > 0.0001
            changed.append(original.name)
        else:
            assert original.tensor_type == updated.tensor_type
            assert np.array_equal(original.data, updated.data)
    assert set(changed) == edits.keys()
    del result
    # Windows can't rename a file with live memory-map views.
    del updated
    temporary.replace(output)
    return changed

def examples(tokenizer, dataset_path, system_path):
    from holdout import CONTROLS, CONVERSATION, IDENTITY
    from verify import TESTS
    result = []
    for row in dataset_path.read_text(encoding="utf-8-sig").splitlines():
        question, answer = row.split(" | ", 1)
        assert not any(question.casefold() == held_out.casefold()
                       for _, held_out in TESTS + IDENTITY + CONTROLS + CONVERSATION)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        assert prompt.endswith("<think>\n\n</think>\n\n"), repr(prompt)
        inputs = tokenizer.encode(prompt, add_special_tokens=False)
        targets = tokenizer.encode(answer + "<|im_end|>", add_special_tokens=False)
        result.append((inputs + targets, [-100] * len(inputs) + targets))
        if system_path and len(result) % 3 != 0:
            # Train with and without the actual deployment prompt to avoid a template shift.
            system = system_path.read_text(encoding="utf-8").strip()
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": question}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            inputs = tokenizer.encode(prompt, add_special_tokens=False)
            result.append((inputs + targets, [-100] * len(inputs) + targets))
    return result

def batch_examples(rows, pad, device):
    width = max(len(tokens) for tokens, _ in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (tokens, targets) in enumerate(rows):
        ids[i, :len(tokens)] = torch.tensor(tokens)
        labels[i, :len(tokens)] = torch.tensor(targets)
        mask[i, :len(tokens)] = 1
    return ids.to(device), labels.to(device), mask.to(device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--output", default="Qwen3-1.7B-Maya.gguf")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--dataset", type=Path, default=HERE / "examples.txt")
    parser.add_argument("--system", type=Path)
    args = parser.parse_args()
    source = args.base.resolve()
    torch.manual_seed(61)
    randomizer = random.Random(61)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cpu":
        torch.set_num_threads(8)
    print("Loading exact GGUF source on", device, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source.parent, gguf_file=source.name, local_files_only=True)
    data = examples(tokenizer, args.dataset, args.system)
    model = AutoModelForCausalLM.from_pretrained(
        source.parent, gguf_file=source.name, dtype=dtype, local_files_only=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval().requires_grad_(False)
    adapters = {}
    start = len(model.model.layers) - 7
    for index, block in enumerate(model.model.layers[start:], start):
        block.self_attn.o_proj = LowRankLinear(block.self_attn.o_proj)
        adapters[f"blk.{index}.attn_output.weight"] = block.self_attn.o_proj
        block.mlp.down_proj = LowRankLinear(block.mlp.down_proj)
        adapters[f"blk.{index}.ffn_down.weight"] = block.mlp.down_proj
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print(f"{len(data)} examples, {sum(p.numel() for p in params)} trainable parameters", flush=True)
    for epoch in range(args.epochs):
        randomizer.shuffle(data)
        losses = []
        for offset in range(0, len(data), args.batch):
            ids, labels, mask = batch_examples(data[offset:offset + args.batch], tokenizer.eos_token_id, device)
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            active = labels[:, 1:] != -100
            logits = model.lm_head(hidden[:, :-1][active])
            loss = F.cross_entropy(logits.float(), labels[:, 1:][active])
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            losses.append(loss.item())
            if offset % (args.batch * 5) == 0:
                print(f"epoch {epoch + 1} example {offset + 1}/{len(data)} loss {loss.item():.3f}", flush=True)
        print(f"epoch {epoch + 1}: mean loss {sum(losses) / len(losses):.4f}", flush=True)
    reader = GGUFReader(source)
    edits = {}
    for tensor in reader.tensors:
        if tensor.name in adapters:
            adapter = adapters[tensor.name]
            delta = (adapter.right.detach() @ adapter.left.detach()).cpu().numpy()
            # Merge into the original quantization's dequantized weights, avoiding BF16 rounding.
            edits[tensor.name] = (dequantize(tensor.data, tensor.tensor_type) + delta).astype("<f2")
    output = HERE / args.output
    changed = copy_with_edited_tensors(source, output, edits)
    with output.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    evidence = {"source": str(source), "artifact": str(output), "sha256": sha256,
                "epochs": args.epochs, "dataset": str(args.dataset), "examples": len(data), "edited_tensors": changed,
                "original_tensors_byte_identical": len(reader.tensors) - len(changed)}
    output.with_suffix(".json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2), flush=True)

if __name__ == "__main__":
    main()





