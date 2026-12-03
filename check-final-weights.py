import hashlib
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

original = json.loads(Path("original-hash.json").read_text(encoding="utf-8-sig"))
evidence = json.loads(Path("Qwen3-1.7B-Maya-v5.json").read_text(encoding="utf-8"))
base = Path(original["Path"])
artifact = Path(evidence["artifact"])
with base.open("rb") as file:
    assert hashlib.file_digest(file, "sha256").hexdigest() == original["Hash"].lower()
with artifact.open("rb") as file:
    assert hashlib.file_digest(file, "sha256").hexdigest() == evidence["sha256"]
source = GGUFReader(base)
output = GGUFReader(artifact)
differences = []
for before, after in zip(source.tensors, output.tensors, strict=True):
    assert before.name == after.name and np.array_equal(before.shape, after.shape)
    if before.name in evidence["edited_tensors"]:
        assert np.isfinite(after.data).all()
        assert np.max(np.abs(after.data.astype(np.float32) - dequantize(before.data, before.tensor_type))) > .0001
        differences.append(before.name)
    else:
        assert before.tensor_type == after.tensor_type and np.array_equal(before.data, after.data)
assert len(differences) == 14 and set(differences) == set(evidence["edited_tensors"])
print(f"PASS source SHA256 and edited SHA256; {len(differences)} tensors changed; {len(source.tensors) - len(differences)} byte-identical.")

