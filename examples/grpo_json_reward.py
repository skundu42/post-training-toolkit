"""Example GRPO custom Python reward verifier for strict JSON extraction tasks.

Compatible with Tensorant's isolated WASI Python reward sandbox (https://tensorant.io/product/rl).
"""
import json


def score(answer: str, reference: str) -> float:
    """Return a reward in [0.0, 1.0] combining valid JSON schema structure and exact field match."""
    try:
        pred = json.loads(answer)
        gold = json.loads(reference)
    except Exception:
        return 0.0

    if not isinstance(pred, dict) or not isinstance(gold, dict) or not gold:
        return 0.0

    # 0.25 for valid JSON object + 0.75 proportional to exact key/value matches
    matches = sum(1 for k, v in gold.items() if pred.get(k) == v)
    return round(0.25 + 0.75 * (matches / len(gold)), 4)
