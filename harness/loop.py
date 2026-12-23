import json
import re
import time
from harness.validator import validate_call
from harness.logger import JSONLLogger

def parse_tool_call(raw_output: str):
    """Parse tool call JSON, stripping markdown fences and extracting the first JSON object."""
    if not raw_output or not isinstance(raw_output, str):
        return None
    text = raw_output.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    candidates = [fence_match.group(1).strip(), text] if fence_match else [text]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        start = candidate.find("{")
        while start != -1:
            try:
                data, _ = decoder.raw_decode(candidate, start)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
            start = candidate.find("{", start + 1)
    return None

def run_episode(
    run_id: str,
    task: dict,
    language: str,
    model_name: str,
    model_hash: str,
    condition: str,
    model_fn,
    logger: JSONLLogger,
    max_attempts: int = 3,
    seed: int = 42,
):
    """
    Runs one task through the K=3 retry loop.
    model_fn(messages) -> (raw_output, input_tokens, output_tokens, latency_ms)
    """
    system_prompt = task["system_prompt"]
    user_prompt = task[language]
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        raw_output, in_tok, out_tok, latency_ms = model_fn(messages)
        if latency_ms is None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        parsed_call = parse_tool_call(raw_output)
        is_valid, error_class, feedback = validate_call(
            raw_output=raw_output,
            parsed_call=parsed_call,
            gold_call=task["gold_call"],
            param_types=task["param_types"],
            alias_map=task["alias_map"],
        )

        logger.log_call({
            "run_id": run_id,
            "task_id": task["task_id"],
            "language": language,
            "model": model_name,
            "model_hash": model_hash,
            "condition": condition,
            "attempt_index": attempt,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "latency_ms": latency_ms,
            "raw_output": raw_output,
            "parsed_call": parsed_call,
            "validator_result": "pass" if is_valid else "fail",
            "error_class": error_class,
            "success_flag": is_valid,
            "seed": seed,
        })

        if is_valid:
            return True, attempt

        # Append identical language-neutral feedback for retry
        messages.append({"role": "assistant", "content": raw_output})
        messages.append({"role": "user", "content": feedback})

    return False, max_attempts


if __name__ == "__main__":
    # Dry-run test simulating an E5 mismatch on attempt 1, then self-correction on attempt 2
    mock_responses = [
        ('{"name": "book_flight", "arguments": {"origin": "சென்னை", "destination": "Bengaluru"}}', 120, 24, 45.0),
        ('{"name": "book_flight", "arguments": {"origin": "Chennai", "destination": "Bengaluru"}}', 150, 22, 40.0),
    ]
    call_idx = {"i": 0}
    def mock_model(msgs):
        resp = mock_responses[call_idx["i"]]
        call_idx["i"] += 1
        return resp

    sample_task = {
        "task_id": "pilot_01",
        "system_prompt": "You are a tool-calling assistant.",
        "TA": "சென்னையிலிருந்து பெங்களூருக்கு விமானம் பதிவு செய்.",
        "gold_call": {"name": "book_flight", "arguments": {"origin": "Chennai", "destination": "Bengaluru"}},
        "param_types": {"origin": "language-invariant", "destination": "language-invariant"},
        "alias_map": {"Chennai": ["சென்னை", "chennai"], "Bengaluru": ["பெங்களூரு", "bengaluru"]},
    }

    logger = JSONLLogger("results/logs/dry_run_test.jsonl")
    solved, attempts = run_episode(
        run_id="dry_run_01",
        task=sample_task,
        language="TA",
        model_name="mock-model",
        model_hash="0000",
        condition="baseline",
        model_fn=mock_model,
        logger=logger,
    )
    print(f"Episode finished: solved={solved}, attempts={attempts}")
    print("Log written to results/logs/dry_run_test.jsonl")
