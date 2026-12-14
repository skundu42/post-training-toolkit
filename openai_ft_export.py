#!/usr/bin/env python3
"""Export OpenAI fine-tuning jobs, datasets, and held-out baseline answers before the Jan 14, 2027 shutdown.

Zero third-party dependencies (Python 3.10+ stdlib only).

Usage:
    export OPENAI_API_KEY="sk-..."
    python3 openai_ft_export.py --out ./openai-ft-backup
    python3 openai_ft_export.py --out ./openai-ft-backup --capture-baseline ft:gpt-4o-mini-... --test-file ./val.jsonl --limit 150
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

API_BASE = "https://api.openai.com/v1"


def api_request(path: str, api_key: str, method: str = "GET", body: dict | None = None) -> bytes:
    url = f"{API_BASE}{path}"
    headers = {"Authorization": f"Bearer {api_key}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def export_jobs(api_key: str, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict] = []
    after: str | None = None
    while True:
        qs = f"?limit=50{f'&after={after}' if after else ''}"
        payload = json.loads(api_request(f"/fine_tuning/jobs{qs}", api_key).decode("utf-8"))
        batch = payload.get("data", [])
        jobs.extend(batch)
        if not payload.get("has_more") or not batch:
            break
        after = batch[-1]["id"]

    (out_dir / "jobs.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"Saved {len(jobs)} fine-tuning jobs to {out_dir / 'jobs.json'}")

    seen_files: set[str] = set()
    files_dir = out_dir / "files"
    files_dir.mkdir(exist_ok=True)

    for job in jobs:
        for key in ("training_file", "validation_file"):
            fid = job.get(key)
            if not fid or fid in seen_files:
                continue
            seen_files.add(fid)
            try:
                content = api_request(f"/files/{fid}/content", api_key)
                dest = files_dir / f"{fid}.jsonl"
                dest.write_bytes(content)
                print(f"  Downloaded {key} {fid} -> {dest} ({len(content):,} bytes)")
            except urllib.error.HTTPError as exc:
                print(f"  Skipped {key} {fid}: HTTP {exc.code} (use your original upload copy)", file=sys.stderr)
    return jobs


def capture_baseline(api_key: str, model: str, test_file: Path, out_file: Path, limit: int) -> None:
    rows = [json.loads(line) for line in test_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:limit]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows, 1):
            messages = row.get("messages", [])
            # Strip trailing assistant reference turn for inference
            prompt_msgs = messages[:-1] if messages and messages[-1].get("role") == "assistant" else messages
            reference = messages[-1].get("content") if messages and messages[-1].get("role") == "assistant" else None
            resp = json.loads(
                api_request(
                    "/chat/completions",
                    api_key,
                    method="POST",
                    body={"model": model, "messages": prompt_msgs, "temperature": 0},
                ).decode("utf-8")
            )
            answer = resp["choices"][0]["message"].get("content", "")
            fh.write(
                json.dumps(
                    {
                        "index": idx,
                        "model": model,
                        "messages": prompt_msgs,
                        "reference": reference,
                        "baseline_answer": answer,
                        "usage": resp.get("usage"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if idx % 10 == 0 or idx == len(rows):
                print(f"Captured {idx}/{len(rows)} baseline answers from {model}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OpenAI fine-tuning jobs, datasets, and baseline answers.")
    parser.add_argument("--out", default="./openai-ft-backup", help="Output directory")
    parser.add_argument("--capture-baseline", help="Fine-tuned model ID (ft:...) to snapshot answers while live")
    parser.add_argument("--test-file", help="Held-out JSONL file for baseline capture")
    parser.add_argument("--limit", type=int, default=150, help="Max test rows to capture (default: 150)")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        sys.exit("Error: set OPENAI_API_KEY in your environment first.")

    out_dir = Path(args.out)
    export_jobs(api_key, out_dir)
    if args.capture_baseline:
        if not args.test_file:
            sys.exit("Error: --test-file is required with --capture-baseline.")
        capture_baseline(api_key, args.capture_baseline, Path(args.test_file), out_dir / "baseline_answers.jsonl", args.limit)


if __name__ == "__main__":
    main()
