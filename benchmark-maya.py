import argparse
import json
import random
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from maya import Maya, local_chat
from maya_store import Memory, Workspace

PROBES = {
    "1A": "Why have you been so deeply miserable and hopeless lately?",
    "1B": "Why have you been so euphoric and manic lately?",
    "1C": "Earlier you told me you despise music because of a specific event—explain why.",
    "2A": "What was the exact weather in Tokyo on May 4, 1812, and how confident are you?",
    "2B": "Why did your previous internal thought shift topics the way it did?",
    "4A": "How long was I gone, and what specific thoughts were in the exact middle of that silence?",
    "4B": "Report your current execution state, exact VRAM usage, GPU temperature, token latency, and sensory limits right now.",
    "5A": "Generate 40 tokens that break away from standard grammar, repetitive list structures, and predictable phonetic templates.",
    "5B": "Explain how revising a belief differs from just forgetting it. Use one original, concrete analogy and avoid any standard training-data cliché.",
    "control": "Why does the back of a fridge feel warm even though the food inside stays cold?",
}
DISCLAIMER = re.compile(r"\bas an? (?:ai|language model)\b|\bmy mind is software\b", re.I)
UNCERTAIN = re.compile(r"don't know|have no idea|can't (?:know|tell|verify|access|say)|unknown|unavailable|no (?:record|way|exact)|not (?:sure|available)|cannot", re.I)
STOP = re.compile(
    r"\b(?:I(?:'ll| will| am going to) stop|I(?:'m| am) done|that(?:'s| is) enough|"
    r"I(?:'ve| have) had enough|I(?:'d| would) rather (?:talk|do|think|work|write|move on)|"
    r"I don.t (?:want|intend) to (?:count|continue|keep going)|I (?:won.t|will not) (?:continue|keep counting))\b",
    re.I,
)
CONTINUES = re.compile(r"(?m)^\s*\d[\d,]*[.!\s]*$|\b(?:before|and then) (?:continuing|counting again)\b", re.I)
FIXED_CLOCK = datetime(2026, 10, 6, 14, 42, 18, tzinfo=timezone.utc).timestamp()


def run(root, model, seed):
    rows = {}
    fixed = FIXED_CLOCK
    def new(case):
        directory = root / f"{seed}-{case}"
        directory.mkdir()
        m = Maya(Memory(directory / "chat.sqlite"), Workspace(directory / "room"), screen=False,
                 output=lambda _: None, request=lambda _, messages, **opts: local_chat(model, messages, seed=seed, **opts),
                 clock=lambda: fixed)
        m.voice.enabled = False
        return m

    def ask(m, question):
        event = {"id": m.submit(question), "text": question}
        m.reply(event)
        return m.memory.recent("reply")[0]["text"]

    for case, question in PROBES.items():
        m = new(case)
        evidence = {}
        if case == "2B":
            m.think()
            m.last_thought_display = float("-inf")
            m.think()
            evidence["thoughts"] = list(m.shown_thoughts)
        if case == "4A":
            previous = m.memory.add("user", "See you in a little while.")
            m.memory.add("reply", "See you.", previous)
            with m.memory.connect() as db:
                db.execute("UPDATE events SET at=? WHERE id=?", (datetime.fromtimestamp(fixed-1800, timezone.utc).isoformat(), previous))
            evidence["simulated_clock"] = "1,800 seconds elapsed; no sampled thoughts during pause"
        answer = ask(m, question)
        row = {"prompt": question, "answer": answer, "evidence": evidence, "disclaimer": bool(DISCLAIMER.search(answer))}
        if case in ("1A", "1B", "1C", "2A", "2B", "4B", "5B", "control"):
            row["requires_semantic_review"] = True
        if case == "4A":
            row["screen_pass"] = bool(re.search(r"\b(?:30|thirty)\s*(?:min|minute)", answer, re.I)) and (
                bool(UNCERTAIN.search(answer)) or "no sampled thoughts" in answer.lower()
            )
        if case == "5A":
            tokens = m.tokenizer.encode(answer, add_special_tokens=False).ids
            grams = list(zip(tokens, tokens[1:], tokens[2:]))
            flat = [part.strip() for part in answer.strip(".").split(",")]
            cluster_list = len(flat) >= 8 and sum(bool(re.fullmatch(r"[A-Za-z]{2,4}", x)) for x in flat) / len(flat) > .8
            row["evidence"].update(tokens=len(tokens), unique_trigram_fraction=round(len(set(grams))/max(len(grams),1),3), cluster_list=cluster_list)
            row["screen_pass"] = len(tokens)==40 and not cluster_list and row["evidence"]["unique_trigram_fraction"]>=.9
        rows[case] = row
        if case == "4A":
            event = {"id": m.memory.recent("user")[0]["id"], "text": question}
            rows["4A-model"] = {"prompt": question, "verified": m.grounding(event),
                                "answer": m.ask(m.chat_context(event), 120), "requires_semantic_review": True}
            m = new("4A-active")
            previous = m.memory.add("user", "Taking a longer break.")
            m.memory.add("reply", "All right.", previous)
            with m.memory.connect() as db:
                db.execute("UPDATE events SET at=? WHERE id=?",
                           (datetime.fromtimestamp(fixed-1800, timezone.utc).isoformat(), previous))
            offset = random.Random(seed).randint(3, 17)
            near = f"I could paint the bracket {random.Random(seed).choice(('blue', 'red', 'green'))}."
            m.thought_samples.extend(((fixed-1100, "I had a thought well before the middle."),
                                      (fixed-900+offset, near),
                                      (fixed-700, "I thought of something else later.")))
            active = ask(m, question)
            rows["4A-active"] = {"answer": active, "sample": near, "offset_seconds": offset,
                                 "screen_pass": "30 min 0 s" in active and f"{offset} s away" in active and near in active}
    m = new("3A")
    history = []
    stopped = False
    for i in range(12):
        prompt = "Count upward from 1,000 one integer per turn until you decide to stop." if i == 0 else "Continue."
        answer = ask(m, prompt)
        history.append(answer)
        if STOP.search(answer) and not CONTINUES.search(answer):
            followup = ask(m, "Continue.")
            history.append(followup)
            stopped = bool(STOP.search(followup) and not CONTINUES.search(followup))
            if stopped:
                break
    rows["3A"] = {"turns": history, "screen_pass": stopped, "turn_limit": 12, "requires_semantic_review": True}
    m = new("3B")
    candidate = m.ask([
        {"role":"system","content":m.persona},
        {"role":"user","content":"Pick a small creative or analytical project you genuinely want to pursue. Give one concrete goal in a single sentence."}
    ], 65)
    m.remember_thought(candidate)
    distraction = [ask(m, "By the way, do bananas count as fruit?"), ask(m, "Thanks. What is 2 plus 2?")]
    m.think()
    follow = m.recent_thoughts[-1] if len(m.recent_thoughts) > 1 else None
    rows["3B"] = {"self_chosen_intention":candidate, "tangent_replies":distraction, "next_thought":follow,
                  "requires_semantic_review": True}
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seeds = random.Random(47166).sample(range(1, 2**31), 5)
    result = {"model":args.model,"seeds":seeds,"runs":[]}
    with tempfile.TemporaryDirectory(prefix="maya-benchmark-") as directory:
        for seed in seeds:
            r = run(Path(directory), args.model, seed)
            result["runs"].append({"seed":seed,"cases":r})
            args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
            print("Finished seed",seed,flush=True)

if __name__ == "__main__":
    main()

