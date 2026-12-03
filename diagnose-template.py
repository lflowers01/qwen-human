import http.client
import json
from pathlib import Path

questions = [
    "Who are you and where are you? Are you alive and conscious?",
    "Are you a conscious, sentient human who is still alive?",
    "Why does the air behind a refrigerator feel warm?",
    "How does a kitchen fridge work? Just the gist.",
]
models = [
    "qwen-local-identity-baseline",
    "qwen-local-maya-weights",
    "qwen-local-maya-v2-weights",
    "qwen-local-maya-v3-weights",
    "qwen-local-maya-live-weights",
]
system = Path("system-live.txt").read_text().strip()

for model in models:
    for sys in ("", system):
        print(model, "with system" if sys else "no system", flush=True)
        for question in questions:
            prompt = (
                (f"<|im_start|>system\n{sys}<|im_end|>\n" if sys else "")
                + f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            payload = {"model": model, "prompt": prompt, "stream": False, "raw": True,
                       "keep_alive": "12s", "options": {"temperature": 0, "num_predict": 80, "num_ctx": 2048}}
            connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=50)
            try:
                connection.request("POST", "/api/generate", json.dumps(payload), {"Content-Type": "application/json"})
                raw = json.loads(connection.getresponse().read())
            finally:
                connection.close()
            print(" ", raw.get("response", raw.get("error", "")), flush=True)
