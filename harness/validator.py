import json

def validate_call(raw_output, parsed_call, gold_call, param_types, alias_map):
    """
    Returns: (is_valid: bool, error_class: str | None, feedback: str | None)
    E1: Wrong function | E2: Missing required param | E3: Extra param
    E4: Wrong type     | E5: Value-language mismatch | E6: Wrong semantic value
    E7: Malformed JSON | E8: No tool call
    """
    if not raw_output or raw_output.strip() == "":
        return False, "E8", "ERROR: No tool call detected."

    if parsed_call is None or not isinstance(parsed_call, dict):
        return False, "E7", "ERROR: Invalid tool call format or JSON."

    pred_fn = parsed_call.get("name")
    pred_args = parsed_call.get("arguments")

    if not pred_fn:
        return False, "E8", "ERROR: No function name provided."
    if not isinstance(pred_args, dict):
        return False, "E7", "ERROR: Arguments must be a valid JSON object."

    gold_fn = gold_call["name"]
    gold_args = gold_call["arguments"]

    if pred_fn != gold_fn:
        return False, "E1", "ERROR: Wrong function. Expected valid schema call."

    missing = set(gold_args.keys()) - set(pred_args.keys())
    if missing:
        return False, "E2", f"ERROR: Missing required parameter(s): {sorted(missing)}."

    extra = set(pred_args.keys()) - set(gold_args.keys())
    if extra:
        return False, "E3", f"ERROR: Unexpected parameter(s): {sorted(extra)}."

    for param, gold_val in gold_args.items():
        pred_val = pred_args[param]

        if type(pred_val) is not type(gold_val):
            return False, "E4", f"ERROR: Parameter '{param}' has wrong type."

        if pred_val == gold_val:
            continue

        if param_types.get(param, "language-invariant") == "free-text":
            continue

        aliases = [a.strip().lower() for a in alias_map.get(str(gold_val), [])]
        if str(pred_val).strip().lower() in aliases:
            if not str(pred_val).isascii():
                return False, "E5", f"ERROR: Invalid canonical value for parameter '{param}'."
            continue

        return False, "E6", f"ERROR: Incorrect value for parameter '{param}'."

    return True, None, None


if __name__ == "__main__":
    gold = {
        "name": "book_flight",
        "arguments": {"origin": "Chennai", "destination": "Bengaluru", "note": "Window seat"}
    }
    param_types = {"origin": "language-invariant", "destination": "language-invariant", "note": "free-text"}
    alias_map = {
        "Chennai": ["சென்னை", "chennai", "madras"],
        "Bengaluru": ["பெங்களூரு", "bangalore", "bengaluru"]
    }

    tests = [
        ("EN exact", {"name": "book_flight", "arguments": {"origin": "Chennai", "destination": "Bengaluru", "note": "Window seat"}}),
        ("TA E5 mismatch", {"name": "book_flight", "arguments": {"origin": "சென்னை", "destination": "Bengaluru", "note": "ஜன்னல் இருக்கை"}}),
        ("TL E6 semantic", {"name": "book_flight", "arguments": {"origin": "Madurai", "destination": "Bengaluru", "note": "Window seat"}}),
        ("E1 wrong fn", {"name": "get_weather", "arguments": {"origin": "Chennai", "destination": "Bengaluru", "note": "Window seat"}}),
    ]

    for label, pred in tests:
        ok, err, msg = validate_call(json.dumps(pred), pred, gold, param_types, alias_map)
        print(f"{label:16s} -> valid={ok}, error={err}, feedback={msg}")
