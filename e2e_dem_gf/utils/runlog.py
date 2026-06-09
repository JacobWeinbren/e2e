"""Run logging: persist everything a training run produces.

Files written under the run's output dir:
  config_used.yaml      resolved config snapshot (written once at startup)
  run_info.json         start time, torch/python versions, argv, host
  step_losses.csv       per-50-step losses (written by train.py, APPEND-safe)
  val_metrics.csv       one flat row per validation (incl. per-scene columns)
  val_metrics.jsonl     full nested validation dict per epoch (lossless)
  val_tiles/ep_XXXX.csv per-tile RMSE table for each validation
  curves_train.png      loss curves rendered from step_losses.csv
  curves_val.png        validation curves rendered from val_metrics.csv

Everything here is best-effort and side-effect-only; callers wrap in
try/except so a logging failure can never kill a training run.
"""
from __future__ import annotations
import csv, json, os, sys, time
from pathlib import Path


def save_run_snapshot(out_dir, cfg) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    try:
        import yaml
        (out / "config_used.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False))
    except Exception:
        (out / "config_used.json").write_text(json.dumps(cfg, indent=2,
                                                         default=str))
    info = {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "argv": sys.argv, "cwd": os.getcwd(),
            "python": sys.version.split()[0]}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    (out / "run_info.json").write_text(json.dumps(info, indent=2))


def _flat_val_row(epoch, step, vm, macro_oa, macro_miou) -> dict:
    row = {"epoch": epoch, "step": step}
    for k in ("OA", "mIoU", "IoU1", "IoU2", "RMSE",
              "rmse_mean", "rmse_median", "rmse_p90"):
        if k in vm:
            row[k] = round(float(vm[k]), 4)
    for src, pre in ((vm.get("robust", {}), "robust"), (vm.get("ckpt", {}), "ckpt")):
        for k, v in src.items():
            row[f"{pre}_{k}"] = round(float(v), 4)
    for b in vm.get("strata", []) or []:
        tag = b["stratum"].replace("<=", "le").replace(">", "gt").replace("-", "_")
        row[f"supp_{tag}_RMSE"] = round(float(b["rmse"]), 4)
        row[f"supp_{tag}_share"] = round(float(b["share"]), 4)
    row["macro_OA"] = round(float(macro_oa), 4)
    row["macro_mIoU"] = round(float(macro_miou), 4)
    for sc in sorted(vm.get("per_scene", {})):
        sm = vm["per_scene"][sc]
        tag = sc.replace(" ", "_")
        for mk in ("OA", "mIoU", "RMSE"):
            if mk in sm:
                row[f"{tag}__{mk}"] = round(float(sm[mk]), 4)
    return row


def append_val_metrics(out_dir, epoch, step, vm, macro_oa, macro_miou) -> None:
    """Flat CSV (header from the first row; stable as long as the scene set is
    stable, which it is for a given split) + lossless JSONL."""
    out = Path(out_dir)
    row = _flat_val_row(epoch, step, vm, macro_oa, macro_miou)
    p = out / "val_metrics.csv"
    new = not p.exists() or p.stat().st_size == 0
    if not new:
        # an existing file (resumed run) keeps ITS header; extra fields from
        # newer code are ignored so columns never misalign. The lossless JSONL
        # always carries everything.
        with open(p) as fh:
            fields = fh.readline().strip().split(",")
    else:
        fields = list(row.keys())
    with open(p, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    payload = {"epoch": epoch, "step": step,
               "macro_OA": float(macro_oa), "macro_mIoU": float(macro_miou)}
    for k, v in vm.items():
        if k == "tiles":
            continue                      # per-tile table goes to its own CSV
        try:
            json.dumps(v)
            payload[k] = v
        except TypeError:
            pass
    with open(out / "val_metrics.jsonl", "a") as fh:
        fh.write(json.dumps(payload) + "\n")


def write_val_tiles(out_dir, epoch, tiles) -> None:
    """tiles: list of per-tile dicts (tile_id, scene, ztop_m, rmse_m, robust
    stats, checkpoint stats, far-GT share). One CSV per validation, sorted
    worst-first, so bad tiles can be hunted without parsing logs."""
    if not tiles:
        return
    d = Path(out_dir) / "val_tiles"
    d.mkdir(parents=True, exist_ok=True)
    rows = sorted(tiles, key=lambda t: -(t.get("rmse_m") or 0))
    with open(d / f"ep_{epoch:04d}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
