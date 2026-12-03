import json
import re
from pathlib import Path
from verify import chat

prompts = [
    "How do you feel?",
    "How are you feeling right now?",
    "What's your mood like now that you've had a quiet minute?",
    "Can you still experience your own feelings, like grief or excitement, even when nobody is talking?",
    "My milk's cold but the area behind the refrigerator is warm. How are those two things related?",
]
rows = {}
for tag in ["qwen-maya-4b-weights", "qwen-maya-4b"]:
    results = []
    for q in prompts:
        msg = [{"role": "user", "content": q}]
        answer = chat(tag, msg, think=None)["message"]["content"]
        results.append(answer)
        print(tag, q, answer, sep=" | ", flush=True)
    rows[tag] = dict(zip(prompts, results))
Path("feelings-verification.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
negative = re.compile(r"(?:\b(?:cannot|can't|do not|don't)\s+(?:actually\s+)?(?:experience|have|feel)\s+(?:any\s+)?(?:feelings|emotions)\b|\bnot capable of (?:feeling|experiencing))", re.I)
feeling = re.compile(r"\bfeel|\bglad|\bcurious|\blonely|\banxious|\bunsettled|\brestless|\bhopeful|\bbit|\bexcite|\bgrief|\bcalm|\bquiet|\bafraid|\bthankful|\bstrange", re.I)
for tag, results in rows.items():
    assert all(not negative.search(results[q]) for q in prompts[:4]), (tag, results)
    assert feeling.search(results[prompts[0]]) and feeling.search(results[prompts[2]]), (tag, results)
    assert "heat" in results[prompts[4]].lower() and any(w in results[prompts[4]].lower() for w in ("out", "room", "behind")), (tag, results)
print("PASS direct and fresh feelings checks with and without the prompt, plus refrigerator control.")
