"""Per-step training curves of every trained model, for MLflow and W&B.

Every `<model>.fit` node returns its history as `{"runs": [{"loss": [...]}, ...]}` (one entry
per seed). `curves` turns it into one long table

    group  run  epoch  metric  value

(`group` is "" here; `epoch` is the logging step), which the tracking hooks (`hooks.py`,
`wandb_hook.py`) log after the node runs.
"""

from __future__ import annotations

import pandas as pd

CURVES = ("loss",)
COLUMNS = ["group", "run", "epoch", "metric", "value"]


def curves(obj) -> pd.DataFrame:
    """Long table of curves from a fit node's output, empty if it is not a history."""
    rows = []
    runs = obj.get("runs") if isinstance(obj, dict) else None
    for r, hist in enumerate(runs if isinstance(runs, list) else []):
        for metric in CURVES:
            for step, value in enumerate((hist or {}).get(metric) or []):
                rows.append(
                    {
                        "group": "",
                        "run": r,
                        "epoch": step,
                        "metric": metric,
                        "value": value,
                    }
                )
    return pd.DataFrame(rows, columns=COLUMNS)


def fit_outputs(node, outputs: dict) -> list[tuple[str, pd.DataFrame]]:
    """(model namespace, curves) for each output of a `<model>.fit` node that has any."""
    if not node.name.endswith(".fit") or not node.namespace:
        return []
    return [(node.namespace, df) for df in map(curves, outputs.values()) if len(df)]


def series_key(ns: str, group: str, run: int, metric: str) -> str:
    """Metric name of one curve, e.g. `topk/train/seed_03/loss`."""
    return "/".join(p for p in [ns, "train", group, f"seed_{run:02d}", metric] if p)
