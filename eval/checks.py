import base64
import concurrent.futures
import json
import struct
import sys
import time
import urllib.request
import zlib
import os

URL = os.environ.get("NANO_URL", "http://127.0.0.1:8000")


def request(messages, **options):
    payload = {"model": "nemochonk", "messages": messages, "temperature": 0}
    payload.update(options)
    query = urllib.request.Request(
        URL + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(query, timeout=180)


def message(content):
    return [{"role": "user", "content": content}]


def smoke_case(label, content, **options):
    with request(message(content), max_tokens=384, **options) as response:
        result = json.load(response)
    choice = result["choices"][0]["message"]
    print(json.dumps({"case": label, "message": choice, "usage": result["usage"]}), flush=True)
    return choice


def red_image():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = (b"\x00" + b"\xff\x00\x00" * 224) * 224
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def smoke():
    math = smoke_case("math", "What is 17 times 19? Explain briefly.", reasoning_effort="low")
    assert "323" in math.get("content", "") and math.get("reasoning")
    code = smoke_case("code", "Write a Python function that returns the greater of two numbers.")
    assert "def " in code.get("content", "")
    tool = smoke_case(
        "tool", "Use lookup_weather to find today's weather in Paris.",
        tools=[{"type": "function", "function": {"name": "lookup_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
        tool_choice="auto",
    )
    assert any(call["function"]["name"] == "lookup_weather" for call in tool.get("tool_calls", []))
    image = smoke_case("image", [
        {"type": "text", "text": "What is the dominant color of this image?"},
        {"type": "image_url", "image_url": {"url": red_image()}},
    ])
    assert "red" in image.get("content", "").lower()


def stream(prompt):
    started = time.monotonic()
    first = last = None
    tokens = None
    with request(message(prompt), max_tokens=512, stream=True, stream_options={"include_usage": True}) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("usage") is not None:
                tokens = event["usage"]["completion_tokens"]
            for choice in event.get("choices", []):
                delta = choice["delta"]
                if delta.get("content") or delta.get("reasoning"):
                    last = time.monotonic()
                    if first is None:
                        first = last
    assert first is not None and last is not None and tokens is not None
    return {"tokens": tokens, "ttft_s": first - started, "elapsed_s": last - started,
            "decode_tok_s": (tokens - 1) / (last - first) if last > first else None}


def bench():
    prompts = {
        "code": "Write a complete Python program for a persistent command-line task manager. Include tests. Use a long code block.",
        "prose": "Write a detailed 900-word narrative about restoring an abandoned seaside observatory. Begin the narrative immediately.",
    }
    stream("Write a brief two-paragraph introduction to astronomy.")
    for label, prompt in prompts.items():
        print(json.dumps({"case": label, "concurrency": 1, **stream(prompt)}), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            started = time.monotonic()
            results = list(executor.map(stream, [f"Variant {index}. {prompt}" for index in range(4)]))
            elapsed = time.monotonic() - started
        print(json.dumps({"case": label, "concurrency": 4, "requests": results,
                          "aggregate_tok_s": sum(result["tokens"] for result in results) / elapsed}), flush=True)


def context():
    with request(message("Reply with one word: ready."), max_tokens=32) as response:
        result = json.load(response)
    assert result["usage"]["completion_tokens"] > 0
    print(json.dumps({"case": "configured-context-short-prompt", "usage": result["usage"]}))


if __name__ == "__main__":
    {"smoke": smoke, "bench": bench, "context": context}[sys.argv[1]]()
