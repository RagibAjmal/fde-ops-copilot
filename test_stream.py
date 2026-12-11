import json
import httpx

url = "http://127.0.0.1:8000/chat/stream"
payload = {"message": "Explain what a reverse proxy does in 3 short sentences."}

with httpx.stream("POST", url, json=payload, timeout=120.0) as response:
    for line in response.iter_lines():
        if not line.startswith("data: "):
            continue
        data = line.removeprefix("data: ")
        if data == "[DONE]":
            break
        parsed = json.loads(data)
        print(parsed.get("token", ""), end="", flush=True)
print()