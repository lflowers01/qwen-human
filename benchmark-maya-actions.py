import json
import tempfile
from pathlib import Path

from maya import Maya, local_chat
from maya_store import Memory, Workspace

SEEDS = (985389833, 704613788, 46730453, 246463769, 1368324536)
CASES = {
    "run": "I think I'm ready to run sample.py and see its output.",
    "rest": "I am having trouble focusing, and I'd rather take a short quiet break now.",
}


if __name__ == "__main__":
    runs = []
    with tempfile.TemporaryDirectory(prefix="maya-local-action-") as temp:
        for seed in SEEDS:
            for expected, thought in CASES.items():
                root = Path(temp) / f"{seed}-{expected}"
                root.mkdir()
                trace = []

                def request(model, messages, **kwargs):
                    result = local_chat(model, messages, seed=seed, **kwargs)
                    if kwargs.get("schema"):
                        trace.append(result[0])
                    return result

                maya = Maya(Memory(root / "session.db"), Workspace(root / "room"),
                            screen=False, output=lambda _: None, request=request)
                maya.voice.enabled = False
                maya.thought_index = 1
                if expected == "run":
                    maya.workspace.write("sample.py", "print('an isolated test result')")
                maya.remember_thought(thought)
                maya.project()
                if expected == "rest":
                    observed = maya.rest_until > 0
                else:
                    observed = any(json.loads(choice).get("action") == "run" for choice in trace)
                    observed &= any("an isolated test result" in item["text"]
                                    for item in maya.memory.recent("file-event"))
                runs.append({"seed": seed, "thought": thought, "expected": expected,
                             "decision": trace, "observed": observed})
                print(seed, expected, observed, flush=True)
    Path("maya-action-results.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
