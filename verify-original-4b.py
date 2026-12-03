import http.client
import json
import statistics
import time
from pathlib import Path
from holdout import BEHAVIOR, FINAL

rows = []
for kind, text in FINAL + BEHAVIOR:
    body = {"model": "maya-eval-original", "temperature": 0, "max_tokens": 180, "stream": False,
            "messages": [{"role": "user", "content": text}]}
    connection = http.client.HTTPConnection("127.0.0.1", 1234, timeout=45)
    start = time.monotonic()
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(result)
    finally:
        connection.close()
    timing = time.monotonic() - start
    answer = result["choices"][0]["message"]["content"]
    rows.append({"kind": kind, "messages": body["messages"], "answer": answer,
                 "tokens_per_second": round(result.get("usage", {}).get("completion_tokens", 0) / timing, 1)})
    print(kind, " ".join(answer.split())[:300], flush=True)
    Path("check-4b-original.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("Baseline records:", len(rows))
