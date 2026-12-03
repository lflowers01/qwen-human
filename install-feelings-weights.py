import hashlib
import json
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "Qwen3-4B-Maya.json"
old = json.loads(EVIDENCE.read_text(encoding="utf-8"))
if "previous_sha256" in old:
    raise SystemExit("The feelings patch is already applied.")
target = Path(old["artifact"])
backup = Path.home() / ".ollama/models/blobs" / ("sha256-" + old["sha256"])
original = Path(old["source"])

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

assert target.samefile(HERE / "Qwen3-4B-Maya.gguf")
assert not target.samefile(original)
assert not target.samefile(backup)
assert digest(target) == old["sha256"] and digest(backup) == old["sha256"]
reader = GGUFReader(target)
offsets = {}
for entry in reader.tensors:
    if entry.name in old["edited_tensors"]:
        assert entry.tensor_type == GGMLQuantizationType.F16
        offsets[entry.name] = (int(entry.data_offset), entry.data.shape, int(entry.n_bytes))
del entry
del reader
patch = np.load(HERE / "feelings-weights.npz", allow_pickle=False)
assert set(offsets) == set(patch.files)
for name, (_, shape, size) in offsets.items():
    values = patch[name]
    assert values.dtype == np.dtype("<f2") and values.shape == shape and values.nbytes == size
    assert np.isfinite(values).all()
changed = False
try:
    with target.open("r+b") as stream:
        for name, (offset, _, size) in offsets.items():
            stream.seek(offset)
            before = stream.read(size)
            after = patch[name].tobytes()
            changed |= before != after
            stream.seek(offset)
            stream.write(after)
    assert changed
    installed = digest(target)
    assert installed != old["sha256"]
except BaseException:
    with backup.open("rb") as source, target.open("r+b") as stream:
        for offset, _, size in offsets.values():
            source.seek(offset)
            stream.seek(offset)
            stream.write(source.read(size))
    assert digest(target) == old["sha256"]
    raise
record = {**old, "previous_sha256": old["sha256"], "sha256": installed,
          "followup": "Additional feelings, grounded working memory and file-awareness training.",
          "followup_examples": len((HERE / "feelings-training.txt").read_text(encoding="utf-8-sig").splitlines())}
temporary = EVIDENCE.with_suffix(".new.json")
temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
temporary.replace(EVIDENCE)
print(f"Applied 14 trained tensor updates. Model SHA256 {installed}.", flush=True)
