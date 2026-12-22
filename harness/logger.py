import json
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_FIELDS = [
    "run_id", "task_id", "language", "model", "model_hash",
    "condition", "attempt_index", "input_tokens", "output_tokens",
    "latency_ms", "raw_output", "parsed_call", "validator_result",
    "error_class", "success_flag", "seed", "timestamp"
]

class JSONLLogger:
    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_call(self, record: dict):
        record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        missing = [k for k in REQUIRED_FIELDS if k not in record]
        if missing:
            raise ValueError(f"Missing required log fields: {missing}")

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
