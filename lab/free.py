"""List the models that cost nothing on OpenRouter, and time one short call to each."""

import json
import os
import time
import urllib.request

KEY = os.environ["OPENAI_COMPAT_API_KEY"].strip()
URL = "https://openrouter.ai/api/v1/"


def call(path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        URL + path, data=json.dumps(body).encode() if body else None,
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=60))


models = [m for m in call("models")["data"]
          if m["id"].endswith(":free") and (m.get("context_length") or 0) >= 60000]
for m in sorted(models, key=lambda m: m.get("created", 0), reverse=True):
    started = time.time()
    try:
        r = call("chat/completions", {"model": m["id"], "max_tokens": 400, "messages": [
            {"role": "user", "content": 'Reply with only this json list: ["a", "b"]'}]})
        said = repr(r["choices"][0]["message"].get("content"))[:60]
    except Exception as exc:  # noqa: BLE001
        said = f"{type(exc).__name__} {exc}"[:60]
    print(f"{m['id']:<58}{m['context_length']:<10}{time.time() - started:<6.1f}{said}", flush=True)
    time.sleep(3)
