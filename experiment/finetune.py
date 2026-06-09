"""Submit and poll DPO fine-tuning jobs for each (user, model) pair.

Workflow:

    python finetune.py submit  # upload jsonl, submit jobs, save manifest
    python finetune.py poll    # poll until terminal state, save model ids

Manifest schema (experiment_artifacts/jobs.json):

    {
        "jobs": [
            {
                "user": "Carlos",
                "base_model": "gpt-4o-mini-2024-07-18",
                "file_id": "file-...",
                "job_id": "ftjob-...",
                "status": "...",
                "fine_tuned_model": "ft:gpt-4o-mini-..."
            },
            ...
        ]
    }
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

from openai_client import get_client


ARTIFACTS = Path(__file__).resolve().parent.parent / "experiment_artifacts"
DPO_DIR = ARTIFACTS / "dpo_jsonl"
MANIFEST = ARTIFACTS / "jobs.json"


USERS = ["Benjamin_Huh", "Carlos", "Nikil"]
MODELS = [
    "gpt-4.1-nano-2025-04-14",
    "gpt-4.1-mini-2025-04-14",
]


def _load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"jobs": []}


def _save_manifest(data: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(data, indent=2))


def submit() -> None:
    client = get_client()
    manifest = _load_manifest()

    file_id_by_user: dict[str, str] = {
        j["user"]: j["file_id"]
        for j in manifest["jobs"]
        if j.get("user") and j.get("file_id")
    }

    for user in USERS:
        jsonl_path = DPO_DIR / f"{user}.jsonl"
        if user not in file_id_by_user:
            with jsonl_path.open("rb") as fh:
                up = client.files.create(file=fh, purpose="fine-tune")
            file_id_by_user[user] = up.id
            print(f"uploaded {user} -> {up.id}")
        else:
            print(f"reusing file for {user}: {file_id_by_user[user]}")

    existing = {(j["user"], j["base_model"]): j for j in manifest["jobs"]}
    for user in USERS:
        for base in MODELS:
            key = (user, base)
            if key in existing and existing[key].get("job_id"):
                print(f"skip already-submitted {user} / {base} -> {existing[key]['job_id']}")
                continue
            try:
                job = client.fine_tuning.jobs.create(
                    training_file=file_id_by_user[user],
                    model=base,
                    method={
                        "type": "dpo",
                        "dpo": {"hyperparameters": {"beta": 0.1}},
                    },
                    suffix=f"{user.lower()[:8]}",
                )
                entry = {
                    "user": user,
                    "base_model": base,
                    "file_id": file_id_by_user[user],
                    "job_id": job.id,
                    "status": job.status,
                    "fine_tuned_model": None,
                }
                print(f"submitted {user} / {base} -> {job.id} ({job.status})")
            except Exception as exc:
                entry = {
                    "user": user,
                    "base_model": base,
                    "file_id": file_id_by_user[user],
                    "job_id": None,
                    "status": f"submit_error: {exc}",
                    "fine_tuned_model": None,
                }
                print(f"FAILED {user} / {base}: {exc}")
            existing[key] = entry

    manifest["jobs"] = list(existing.values())
    _save_manifest(manifest)


def poll(sleep_s: int = 30, max_wait_min: int = 90) -> None:
    client = get_client()
    manifest = _load_manifest()
    deadline = time.time() + max_wait_min * 60

    terminal = {"succeeded", "failed", "cancelled"}
    while time.time() < deadline:
        any_pending = False
        for entry in manifest["jobs"]:
            if not entry.get("job_id"):
                continue
            if entry.get("status") in terminal and entry.get("fine_tuned_model"):
                continue
            try:
                job = client.fine_tuning.jobs.retrieve(entry["job_id"])
                entry["status"] = job.status
                entry["fine_tuned_model"] = job.fine_tuned_model
                if job.status not in terminal:
                    any_pending = True
            except Exception as exc:
                entry["status"] = f"poll_error: {exc}"
                any_pending = True
        _save_manifest(manifest)
        n_done = sum(1 for e in manifest["jobs"] if e.get("status") == "succeeded")
        n_fail = sum(1 for e in manifest["jobs"] if e.get("status") == "failed")
        n_total = sum(1 for e in manifest["jobs"] if e.get("job_id"))
        print(f"[{time.strftime('%H:%M:%S')}] {n_done}/{n_total} succeeded, {n_fail} failed")
        if not any_pending:
            break
        time.sleep(sleep_s)

    print("poll done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["submit", "poll", "status"])
    ap.add_argument("--sleep", type=int, default=30)
    ap.add_argument("--max-wait-min", type=int, default=90)
    args = ap.parse_args()

    if args.action == "submit":
        submit()
    elif args.action == "poll":
        poll(sleep_s=args.sleep, max_wait_min=args.max_wait_min)
    elif args.action == "status":
        m = _load_manifest()
        for j in m["jobs"]:
            print(f"{j['user']:14s} {j['base_model']:30s} {j.get('status')} {j.get('fine_tuned_model') or ''}")
