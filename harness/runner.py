import json
import time
import urllib.request
from harness.logger import JSONLLogger
from harness.loop import run_episode

OLLAMA_URL = "http://localhost:11434/api/chat"

def make_ollama_fn(model_tag: str, max_tokens: int = 512, seed: int = 42):
    def model_fn(messages):
        payload = {
            "model": model_tag,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": max_tokens,
                "seed": seed,
            },
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        raw_output = data.get("message", {}).get("content", "")
        in_tok = int(data.get("prompt_eval_count", 0))
        out_tok = int(data.get("eval_count", 0))
        return raw_output, in_tok, out_tok, latency_ms
    return model_fn

def run_pilot(tasks_path: str, log_path: str, model_tag: str, languages=("EN",), condition="baseline"):
    logger = JSONLLogger(log_path)
    model_fn = make_ollama_fn(model_tag)
    with open(tasks_path, "r", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    for lang in languages:
        for task in tasks:
            solved, attempts = run_episode(
                run_id=f"{model_tag}_{condition}_{lang}",
                task=task,
                language=lang,
                model_name=model_tag,
                model_hash="ollama-local",
                condition=condition,
                model_fn=model_fn,
                logger=logger,
                max_attempts=3,
                seed=42,
            )
            print(f"[{lang}] {task['task_id']} -> solved={solved}, attempts={attempts}")

if __name__ == "__main__":
    # Replace with your 20-task pilot JSONL once ready
    print("Runner ready. Call run_pilot(tasks_path, log_path, model_tag).")
