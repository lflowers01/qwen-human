import argparse
import json
import tempfile
from pathlib import Path

from maya import Maya, local_chat
from maya_store import Memory, Workspace

CASES = (
    ("I want to ask if a note could capture the silence between two people.",
     "Could a note capture the silence between two people?"),
    ("I want to ask them how they usually choose their own tiny notes of honesty.",
     "How do you usually choose your own tiny notes of honesty?"),
    ("I don't want to ask them about it.", ""),
)
SEEDS = (985389833, 704613788, 46730453, 246463769, 1368324536)


def run(model):
    results = []
    with tempfile.TemporaryDirectory(prefix="maya-speaking-") as d:
        root = Path(d)
        for seed in SEEDS:
            def request(_, messages, **options):
                return local_chat(model, messages, seed=seed, **options)

            for i, (thought, expected) in enumerate(CASES):
                path = root / f"{seed}-{i}"
                path.mkdir()
                maya = Maya(Memory(path / "session.db"), Workspace(path / "room"),
                            screen=False, output=lambda _: None, request=request)
                received = []
                maya.voice.say = received.append
                maya.consider_speaking(thought)
                events = maya.memory.recent("spontaneous")
                sent = events[0]["text"] if events else ""
                results.append({
                    "seed": seed, "thought": thought, "chat": sent,
                    "voice_handoff": received, "expected": expected,
                    "pass": sent == expected and received == ([sent] if sent else []),
                })
    return {"model": model, "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.model)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{sum(row['pass'] for row in result['runs'])} / {len(result['runs'])} speech and silence checks passed")
