"""OpenRouter client shared by the UI and evaluation CLI."""
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


def request(endpoint, **payload):
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set OPENROUTER_API_KEY in .env before querying.")
    req = Request("https://openrouter.ai/api/v1/" + endpoint,
                  data=json.dumps(payload).encode(),
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urlopen(req, timeout=90) as response:
        result = json.load(response)
    if "error" in result:
        raise RuntimeError("OpenRouter request failed. Check model access and credits.")
    return result


def generate(prompt):
    result = request("chat/completions",
                     model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini"),
                     messages=[{"role": "user", "content": prompt}],
                     temperature=0, max_tokens=256, response_format={"type": "json_object"})
    return result["choices"][0]["message"]["content"]


def embed(texts):
    result = request("embeddings", input=texts,
                     model=os.getenv("OPENROUTER_EMBED_MODEL", "openai/text-embedding-3-small"))
    rows = sorted(result["data"], key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(texts))):
        raise ValueError("Incomplete embedding batch")
    return [row["embedding"] for row in rows]
