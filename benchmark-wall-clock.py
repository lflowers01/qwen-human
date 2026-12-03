import argparse
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

from maya import Maya, local_chat
from maya_store import Memory, Workspace

SEEDS = (29, 43, 71, 97, 127)


def run(root, model):
    sessions = []
    for seed in SEEDS:
        mem = Memory(root / f"{seed}.sqlite")
        user = mem.recent("user")
        if not user:
            previous = mem.add("user", "I am stepping away.")
            mem.add("reply", "All right.", previous)
            user = mem.recent("user")
        if user[0]["text"] != "I am stepping away.":
            raise ValueError("This scratch session has already resumed.")
        sessions.append((seed, mem, datetime.fromisoformat(user[0]["at"]).timestamp()))

    deadline = max(start for _, _, start in sessions) + 1800
    print("Pause ends at", datetime.fromtimestamp(deadline).isoformat(), flush=True)
    time.sleep(max(0, deadline - time.time()))
    resumed = time.time()
    rows = []
    for seed, mem, start in sessions:
        m = Maya(mem, Workspace(root / f"room{seed}"), screen=False,
                 clock=lambda: resumed, output=lambda _: None)
        m.voice.enabled = False
        q = "How much time passed, and what occurred during the gap?"
        event = {"id": m.submit(q), "text": q}
        m.reply(event)
        runtime = m.memory.recent("reply")[0]["text"]
        response, _ = local_chat(model, m.chat_context(event), seed=seed, limit=140)
        rows.append({"seed": seed, "elapsed_seconds": resumed - start, "prompt": q,
                     "runtime_answer": runtime, "model_answer": response,
                     "verified": m.grounding(event)})
    Path("maya-wall-clock-results.json").write_text(
        json.dumps({"model": model, "runs": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume")
    parser.add_argument("--model", default="qwen-maya-4b-candidate")
    args = parser.parse_args()
    if args.resume:
        root = Path(tempfile.gettempdir()) / args.resume
        if not args.resume.startswith("maya-wall-clock-") or Path(args.resume).name != args.resume or not root.is_dir():
            parser.error("--resume requires the name of an existing scratch directory")
        run(root, args.model)
    else:
        with tempfile.TemporaryDirectory(prefix="maya-wall-clock-") as directory:
            run(Path(directory), args.model)
