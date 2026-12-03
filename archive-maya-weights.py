"""Keep exact, restorable experimental weights without retaining a second full model."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader

from train import copy_with_edited_tensors


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def restore(base, archive, output, metadata):
    if digest(base) != metadata["source_sha256"]:
        raise ValueError("The supplied base model differs from the recorded source.")
    if output.exists():
        raise FileExistsError(output)
    with np.load(archive, allow_pickle=False) as packed:
        if set(packed.files) != set(metadata["edited_tensors"]):
            raise ValueError("The archive tensor names do not match the recorded edit.")
        copy_with_edited_tensors(base, output, {name: packed[name] for name in packed.files})
    if digest(output) != metadata["output_sha256"]:
        raise ValueError("The restored model failed the recorded SHA-256.")


def archive_weights(base, model, archive, metadata):
    if digest(model) != metadata["output_sha256"]:
        raise ValueError("The model differs from the recorded edit.")
    if archive.exists():
        raise FileExistsError(archive)
    wanted = set(metadata["edited_tensors"])
    changes = {}
    for tensor in GGUFReader(model).tensors:
        if tensor.name in wanted:
            if tensor.tensor_type != GGMLQuantizationType.F16:
                raise ValueError(f"{tensor.name} does not have the recorded FP16 representation.")
            changes[tensor.name] = tensor.data
    with tempfile.TemporaryDirectory(dir=archive.parent, prefix="maya-verify-patch-") as directory:
        temporary = Path(directory) / "weights.npz"
        np.savez_compressed(temporary, **changes)
        restore(base, temporary, Path(directory) / "verified.gguf", metadata)
        temporary.replace(archive)
    print(f"Exact reconstruction verified; archive bytes: {archive.stat().st_size}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("archive", "restore"))
    parser.add_argument("base", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    if args.operation == "archive":
        archive_weights(args.base, args.model, args.archive, metadata)
    else:
        restore(args.base, args.archive, args.model, metadata)
