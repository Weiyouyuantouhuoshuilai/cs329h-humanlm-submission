import json
import math
import re

def parse_scores(raw, metric, states):
    text = raw.strip()
    if text.startswith(chr(96) * 3):
        text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text).strip()
    def reject_duplicates(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError(f"Duplicate judge key: {k}")
            result[k] = v
        return result
    data = json.loads(text, object_pairs_hook=reject_duplicates)
    expected = set(states) if metric == "response_states" else {"1", "key_points"}
    if set(data) != expected:
        raise ValueError(f"Wrong metric/candidate keys: {set(data)} expected {expected}")
    names = states if metric == "response_states" else ["1"]
    output = {}
    for name in names:
        item = data[name]
        if not isinstance(item, dict) or not isinstance(item.get("thought"), str):
            raise ValueError("Missing judge rationale")
        value = item.get("score")
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid score: do not clamp or convert failures to zero")
        output[name if metric == "response_states" else metric] = float(value)
    return output
