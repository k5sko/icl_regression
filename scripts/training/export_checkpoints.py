#!/usr/bin/env python3
"""Export all 577 clean final-LR model checkpoints from W&B into checkpoints/ + tarball.

Maintainer-only script (requires WANDB_API_KEY in .env or environment). End users and
graders do NOT need to run this script — they download the packaged tarball automatically
via ./reproduce_from_checkpoints.sh (no W&B credentials required).

Exports:
  - 164 finite-M E1 runs (81 @ 500K -> 1 ckpt each; 83 @ 1M -> 500K + 1M ckpts each) = 247 ckpts
  - 15 M=inf E1 runs (3 optimizers x 5 seeds x 22 trajectory ckpts)                 = 330 ckpts
  Total = 577 exact fp32 EMA checkpoints (~470 MB uncompressed, ~430 MB tar.gz).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
import wandb

PROJ = "cs182-proj/icl_regression"
TARGET_SPECS: dict[str, tuple[float, float | None]] = {
    "sgd": (0.01, None),
    "adam": (0.001, None),
    "muon": (0.0001, 0.0003),
}


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _strip_raw_weights(src_pt: Path, dst_pt: Path) -> int:
    """Save lossless fp32 EMA checkpoint without redundant raw_model_state_dict."""
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    slim = {
        "step": int(ckpt["step"]),
        "uses_ema": bool(ckpt.get("uses_ema", True)),
        "model_state_dict": ckpt["model_state_dict"],
        "config": ckpt["config"],
    }
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_pt.with_suffix(".pt.tmp")
    torch.save(slim, tmp)
    tmp.replace(dst_pt)
    return dst_pt.stat().st_size


def _select_clean_runs(api: wandb.Api) -> list[dict]:
    """Query W&B and deduplicate to the 179 clean final-LR runs."""
    dedup: dict[tuple[str, int, str], tuple[int, str, dict]] = {}
    for opt, (target_lr, target_aux) in TARGET_SPECS.items():
        flt: dict = {"group": f"e1_{opt}", "state": "finished", "config.optim.lr": target_lr}
        if target_aux is not None:
            flt["config.optim.aux_lr"] = target_aux
        runs = list(api.runs(PROJ, filters=flt, per_page=200))
        print(f"[export] {opt}: {len(runs)} finished runs matching clean LR", flush=True)

        for run in runs:
            summ = run.summary._json_dict if hasattr(run.summary, "_json_dict") else dict(run.summary)
            if summ.get("status") != "completed":
                continue
            c_opt = run.config.get("optim", {})
            lr = summ.get("lr") if summ.get("lr") is not None else c_opt.get("lr")
            aux_lr = summ.get("aux_lr") if summ.get("aux_lr") is not None else c_opt.get("aux_lr")
            if lr is None or abs(float(lr) - target_lr) > 1e-6:
                continue
            if target_aux is not None and (aux_lr is None or abs(float(aux_lr) - target_aux) > 1e-6):
                continue

            batch_size = int(summ.get("batch_size") or run.config.get("batch_size") or 256)
            if batch_size != 256:
                continue

            num_tasks = summ.get("num_tasks")
            if num_tasks is None:
                num_tasks = run.config.get("task", {}).get("num_tasks")
            m_label = "inf" if num_tasks is None else str(int(num_tasks))

            seed = int(summ.get("seed") if summ.get("seed") is not None else run.config.get("seed", 0))
            total_steps = int(summ.get("total_steps") or run.config.get("total_steps") or 0)
            created = str(getattr(run, "created_at", ""))
            run_id = str(summ.get("run_id") or run.name)

            key = (opt, seed, m_label)
            entry = {
                "run_id": run_id,
                "optimizer": opt,
                "lr": float(lr),
                "aux_lr": float(aux_lr) if aux_lr is not None else None,
                "seed": seed,
                "num_tasks": None if m_label == "inf" else int(m_label),
                "m_label": m_label,
                "total_steps": total_steps,
                "_run": run,
            }
            if key not in dedup or (total_steps, created) > (dedup[key][0], dedup[key][1]):
                dedup[key] = (total_steps, created, entry)

    def _m_sort(m_lbl: str) -> int:
        return 10**9 if m_lbl == "inf" else int(m_lbl)

    items = [v[2] for v in dedup.values()]
    items.sort(key=lambda e: (e["optimizer"], e["seed"], _m_sort(e["m_label"])))
    return items


def _wanted_filenames(entry: dict, available: list[str]) -> list[str]:
    if entry["m_label"] == "inf":
        return sorted(f for f in available if f.startswith("step_") and f.endswith(".pt"))
    if entry["total_steps"] >= 900_000:
        want = ["step_0500000.pt", "step_1000000.pt"]
    else:
        want = ["step_0500000.pt"]
    return [f for f in want if f in available]


def _export_one(entry: dict, out_dir: Path) -> dict:
    run = entry["_run"]
    run_id = entry["run_id"]
    run_out = out_dir / run_id
    run_out.mkdir(parents=True, exist_ok=True)

    # Check if already exported locally (resumable)
    if entry["m_label"] == "inf":
        existing = sorted(p.name for p in run_out.glob("step_*.pt"))
        if len(existing) >= 22:
            return {
                **{k: v for k, v in entry.items() if k != "_run"},
                "files": existing,
                "bytes": sum((run_out / f).stat().st_size for f in existing),
                "cached": True,
            }
    else:
        expected = ["step_0500000.pt", "step_1000000.pt"] if entry["total_steps"] >= 900_000 else ["step_0500000.pt"]
        if all((run_out / f).exists() for f in expected):
            return {
                **{k: v for k, v in entry.items() if k != "_run"},
                "files": expected,
                "bytes": sum((run_out / f).stat().st_size for f in expected),
                "cached": True,
            }

    # Fetch exact model artifact logged by this specific clean-LR run
    model_arts = [a for a in run.logged_artifacts() if a.type == "model"]
    if not model_arts:
        raise RuntimeError(f"No model artifact logged on run {run_id} ({run.id})")
    art = model_arts[-1]
    avail = [f.name for f in art.files()]
    want = _wanted_filenames(entry, avail)
    if not want:
        raise RuntimeError(f"Expected checkpoint files not found in {art.name}: avail={avail}")

    total_bytes = 0
    with tempfile.TemporaryDirectory(prefix="wb_ckpt_") as td:
        tmp_root = Path(td)
        for fname in want:
            dst = run_out / fname
            if dst.exists():
                total_bytes += dst.stat().st_size
                continue
            src = Path(art.get_entry(fname).download(root=str(tmp_root)))
            total_bytes += _strip_raw_weights(src, dst)

    return {
        **{k: v for k, v in entry.items() if k != "_run"},
        "artifact": art.qualified_name,
        "files": want,
        "bytes": total_bytes,
        "cached": False,
    }


def _pack_tarball(ckpt_dir: Path, tar_path: Path) -> str:
    print(f"[export] Packing {ckpt_dir}/ -> {tar_path} ...", flush=True)
    t0 = time.perf_counter()
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        tf.add(ckpt_dir, arcname="checkpoints")
    h = hashlib.sha256()
    with tar_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    sha_path = Path(f"{tar_path}.sha256")
    sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    mb = tar_path.stat().st_size / (1024 * 1024)
    print(
        f"[export] Packed {tar_path} ({mb:.1f} MB, sha256={digest[:16]}...) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export all 577 clean checkpoints from W&B and package tar.gz.")
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--tarball", type=str, default="checkpoints_v1.tar.gz")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-tarball", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    load_dotenv()
    api = wandb.Api(timeout=60)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = _select_clean_runs(api)
    print(f"[export] Exporting {len(entries)} clean runs into {out_dir}/ using {args.workers} workers ...", flush=True)

    manifest_runs: list[dict] = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_export_one, e, out_dir): e for e in entries}
        for fut in as_completed(futs):
            rec = fut.result()
            manifest_runs.append(rec)
            done += 1
            if done % 20 == 0 or done == len(entries):
                n_files = sum(len(r["files"]) for r in manifest_runs)
                mb = sum(r["bytes"] for r in manifest_runs) / (1024 * 1024)
                print(f"  [{done}/{len(entries)}] runs exported ({n_files} ckpts, {mb:.1f} MB)", flush=True)

    def _m_sort(m_lbl: str) -> int:
        return 10**9 if m_lbl == "inf" else int(m_lbl)

    manifest_runs.sort(key=lambda r: (r["optimizer"], int(r["seed"]), _m_sort(r["m_label"])))
    total_ckpts = sum(len(r["files"]) for r in manifest_runs)
    total_mb = sum(r["bytes"] for r in manifest_runs) / (1024 * 1024)

    manifest = {
        "format_version": 1,
        "dtype": "float32",
        "uses_ema": True,
        "num_runs": len(manifest_runs),
        "num_checkpoints": total_ckpts,
        "total_mb": round(total_mb, 2),
        "runs": [{k: v for k, v in r.items() if k != "cached"} for r in manifest_runs],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[export] Wrote {out_dir / 'manifest.json'} ({len(manifest_runs)} runs, {total_ckpts} ckpts, {total_mb:.1f} MB) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    if not args.skip_tarball:
        _pack_tarball(out_dir, Path(args.tarball))


if __name__ == "__main__":
    main()
