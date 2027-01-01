"""Print what is left on the OpenRouter account (numbers only)."""

import json
import os
import urllib.request

for path in ("credits", "key"):
    request = urllib.request.Request(
        f"https://openrouter.ai/api/v1/{path}",
        headers={"Authorization": "Bearer " + os.environ["OPENAI_COMPAT_API_KEY"].strip()},
    )
    try:
        data = json.load(urllib.request.urlopen(request, timeout=30))["data"]
        print(path, {k: v for k, v in data.items() if isinstance(v, int | float | None)})
    except Exception as exc:  # noqa: BLE001
        print(path, type(exc).__name__, exc)
