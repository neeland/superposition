#!/usr/bin/env python3
"""Build the report: docs/index.html, a single-page learning portal.

    python3 scripts/build_docs.py          # after scripts/freeze_reference.py

Inputs: `docs/debate.yml` (the question, definitions, claims, hypotheses, staged plan, links
to the running systems) and `reference/` (the frozen reference run). Output: one HTML file with
interactive plotly charts; every block is a summary line that expands for detail. The slide
version of the same content is `lessons/00 Quickstart - The Debate.md`.

Without `reference/` the page is still built; the results section says the run is pending.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
REF, OUT = ROOT / "reference", ROOT / "docs" / "index.html"
BADGE = {"established": "#059669", "interpretation": "#d97706", "open": "#7c3aed"}
KINDS = ["Foundation", "Method", "Evaluation", "Challenge", "Commentary"]
esc = html.escape


def details(summary: str, body: str, open_: bool = False) -> str:
    return f"<details{' open' if open_ else ''}><summary>{summary}</summary>{body}</details>"


def link(src: dict) -> str:
    base = f'<a href="{esc(src["url"])}" target="_blank" rel="noopener">{esc(src["cite"])}</a>'
    if "arxiv.org/abs/" in src["url"]:
        pid = src["url"].rstrip("/").split("/")[-1]
        if pid not in ("1711.00464", "1811.12359"):
            base += f' · <a href="https://huggingface.co/papers/{esc(pid)}" target="_blank" rel="noopener">hf.co/papers/{esc(pid)}</a>'
    return base


def chart(div: str, traces: list, layout: dict) -> str:
    """One plotly chart; themed for light and dark pages by the script at the end."""
    return (f'<div id="{div}" class="chart"></div><script>CHARTS.push(["{div}", '
            f"{json.dumps(traces)}, {json.dumps(layout)}]);</script>")  # fmt: skip


def timeline(d: dict) -> str:
    """Every source by date and kind: hover for the citation, click a claim below for detail."""
    traces = []
    for kind in KINDS:
        s = {k: v for k, v in d["sources"].items() if v["kind"] == kind}
        traces.append({"x": [v["date"] for v in s.values()], "y": [kind] * len(s), "name": kind,
                       "text": [v["cite"] for v in s.values()], "mode": "markers", "type": "scatter",
                       "marker": {"size": 16}, "hovertemplate": "%{text}<extra></extra>"})  # fmt: skip
    return chart("timeline", traces, {"height": 260, "showlegend": False,
                                      "margin": {"l": 100, "r": 10, "t": 10, "b": 30}})  # fmt: skip


def definitions(d: dict) -> str:
    out = []
    for item in d["definitions"]:
        rows = "".join(
            f"<li><b>{esc(d['sources'][r['who']]['cite'].split(',')[0])}:</b> {esc(r['text'])}"
            f"<blockquote>“{esc(r['quote'])}”</blockquote></li>"
            for r in item["readings"]
        )
        body = f"<ul>{rows}</ul><p><b>Why it matters.</b> {esc(item['why_it_matters'])}</p>"
        out.append(details(f"<b>{esc(item['term'])}</b>: {len(item['readings'])} readings", body))
    return "".join(out)


def claims(d: dict) -> str:
    out = []
    for c in d["claims"]:
        ours = c.get("ours") or {}
        run = " · ".join(f"{k}: <code>{esc(str(v))}</code>" for k, v in ours.items())
        body = (f"<blockquote>“{esc(c['quote'])}”</blockquote><p><b>Source.</b> "
                f"{link(d['sources'][c['who']])}. {esc(c['where'])}.</p>"
                + (f"<p><b>In this repo.</b> {run}</p>" if run else ""))  # fmt: skip
        badge = f'<span class="badge" style="background:{BADGE[c["status"]]}">{c["status"]}</span>'
        out.append(details(f"{badge} <b>{c['id']}</b> {esc(c['claim'])}", body))
    return "".join(out)


def results() -> str:
    """Published vs reproduced, from reference/: a chart, the table, and the environment."""
    if not (REF / "reconciliation.csv").exists():
        return "<p><i>Reference run pending: <code>kedro run</code>, then <code>python3 scripts/freeze_reference.py</code>.</i></p>"
    rec = pd.read_csv(REF / "reconciliation.csv")
    env = json.loads((REF / "environment.json").read_text())
    labels = (rec.model + " · " + rec.metric).tolist()
    traces = [{"x": labels, "y": rec.expected.tolist(), "name": "published", "type": "bar"},
              {"x": labels, "y": rec.actual.tolist(), "name": "this repo", "type": "bar"}]  # fmt: skip
    rows = "".join(
        f"<tr><td>{r.model}</td><td>{r.metric}</td><td>{r.expected:g}</td><td>{r.actual:.4g}</td>"
        f"<td>{r.tolerance:.3g}</td><td class='{r.status}'>{r.status}</td><td>{esc(r.source)}</td></tr>"
        for r in rec.itertuples()
    )
    table = ("<table><tr><th>Model</th><th>Metric</th><th>Published</th><th>This repo</th>"
             f"<th>Tolerance</th><th>Status</th><th>Source</th></tr>{rows}</table>")  # fmt: skip
    meta = (f"<p class='meta'>Model version <b>{env['version']}</b> · commit <code>{env['commit']}</code>"
            f" · frozen {env['frozen']} · device {env['device']} · data generated by the pipelines "
            f"from their seeds · reproduce: <code>scripts/full_run.sh</code></p>")  # fmt: skip
    out = meta + chart("recon", traces, {"barmode": "group", "height": 320,
                                         "margin": {"l": 40, "r": 10, "t": 10, "b": 110}})  # fmt: skip
    out += details(
        f"{(rec.status == 'PASS').sum()} PASS, {(rec.status == 'FAIL').sum()} FAIL: the table",
        table,
    )
    for name, title in [("toy", "Toy models: features represented vs dimensions (H3)"),
                        ("sae", "Dictionaries & beta-VAE: which gaps in feature recovery are real (H7, H9)"),
                        ("abs", "Hierarchical features: feature absorption and Matryoshka SAEs (H8)"),
                        ("probe", "Probes: which gaps under covariate shift are real (H1, H4)"),
                        ("tx", "Transformer & MLP squeeze: clean neurons vs clean SAE latents (H2, H6)")]:  # fmt: skip
        f = REF / f"{name}_findings.csv"
        if f.exists():
            out += details(title, pd.read_csv(f).round(4).to_html(index=False, border=0))
    if (REF / "metrics.csv").exists():
        m = pd.read_csv(REF / "metrics.csv")
        sae_m = m[m.pipeline == "sae"].pivot(index="model", columns="metric", values="value")
        if {"coding_bits", "explained_variance", "mcc"}.issubset(sae_m.columns):
            rd_trace = [{
                "x": sae_m["coding_bits"].tolist(),
                "y": (1.0 - sae_m["explained_variance"]).tolist(),
                "text": [f"{idx} (MCC={r.mcc:.3f}, seed_mcc={r.seed_mcc:.3f})"
                         for idx, r in sae_m.iterrows()],
                "mode": "markers+text",
                "textposition": "top center",
                "type": "scatter",
                "marker": {"size": 12},
            }]
            out += details(
                "Rate-Distortion plane: beta-VAE vs sparse dictionaries (H7)",
                chart("rd", rd_trace, {
                    "height": 300,
                    "xaxis": {"title": "rate (bits / input)"},
                    "yaxis": {"title": "distortion (1 - explained variance)"},
                    "margin": {"l": 60, "r": 20, "t": 20, "b": 50},
                }),
            )
    for lm_dir in sorted(REF.glob("stage1_*")):
        if not (lm_dir / "stage1_rows.csv").exists():
            continue
        rows_df = pd.read_csv(lm_dir / "stage1_rows.csv")
        lm_meta = json.loads((lm_dir / "stage1_meta.json").read_text())
        agg = rows_df.groupby("method")[["auroc_test", "auroc_ood"]].mean().sort_values("auroc_ood")
        lm_traces = [
            {"x": agg.index.tolist(), "y": agg["auroc_test"].round(4).tolist(), "name": "ID test AUROC", "type": "bar"},
            {"x": agg.index.tolist(), "y": agg["auroc_ood"].round(4).tolist(), "name": "OOD AUROC", "type": "bar"},
        ]
        rd_tbl = pd.DataFrame(lm_meta["dictionaries"]).T.round(4).to_html(border=0)
        find_tbl = pd.read_csv(lm_dir / "findings.csv").round(4).head(10).to_html(index=False, border=0)
        hook_txt = f" ({lm_meta['hook']})" if lm_meta.get("hook") else ""
        n_saes = sum(1 for k in lm_meta["dictionaries"] if k != "beta_vae")
        lm_body = (
            f"<p class='meta'>Model <b>{esc(lm_meta['model'])}</b> layer {lm_meta['layer']}{esc(hook_txt)} · "
            f"{lm_meta['n_samples']} samples/split · k={lm_meta['k']} · 5 public NLP tasks "
            f"(incl. SST-2 → IMDb OOD sentiment shift)</p>"
            + chart(f"chart_{lm_dir.name}", lm_traces, {
                "barmode": "group",
                "height": 310,
                "yaxis": {"title": "mean AUROC", "range": [0.7, 1.0]},
                "margin": {"l": 50, "r": 10, "t": 15, "b": 110},
            })
            + f"<h4>Dictionary Rate-Distortion on real {esc(lm_meta['model'])} activations</h4>"
            + rd_tbl
            + "<h4>Top paired OOD gaps (Holm-adjusted over 5 tasks)</h4>"
            + find_tbl
        )
        out += details(
            f"Stage 1 (Real LLM): {esc(lm_meta['model'])} Layer {lm_meta['layer']}{esc(hook_txt)}"
            f" — Dense vs Neurons vs beta-VAE vs {n_saes} public SAEs",
            lm_body,
        )
    return out


def hypotheses(d: dict) -> str:
    out = []
    for h in d["hypotheses"]:
        body = (f"<p><b>Tests claims:</b> {', '.join(h['tests'])}</p>"
                f"<p><b>Experiment.</b> {esc(h['experiment'])}</p>")  # fmt: skip
        out.append(details(f"<span class='badge' style='background:#2563eb'>stage {h['stage']}</span> "
                           f"<b>{h['id']}</b> {esc(h['question'])}", body))  # fmt: skip
    return "".join(out)


def plan(d: dict) -> str:
    out = []
    for s in d["stages"]:
        keys = ["runs", "models_data", "compute", "code", "metric", "controls", "limits"]
        rows = "".join(f"<tr><th>{k.replace('_', ' and ')}</th><td>{esc(s[k])}</td></tr>"
                       for k in keys if k in s)  # fmt: skip
        out.append(details(f"<b>Stage {s['id']}</b> {esc(s['name'])} <i>({esc(s['status'])})</i>",
                           f"<table>{rows}</table>"))  # fmt: skip
    return "".join(out)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Superposition portal</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><script>const CHARTS = [];</script>
<style>
:root {{ --bg:#fff; --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --card:#f6f8fa; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --line:#3d444d; --card:#151b23; }} }}
body {{ background:var(--bg); color:var(--fg); font:16px/1.55 system-ui,sans-serif; max-width:980px; margin:0 auto; padding:16px; }}
h1 {{ margin-bottom:4px; }} h2 {{ margin-top:36px; border-bottom:1px solid var(--line); padding-bottom:4px; }}
.lead {{ font-size:1.15em; }} .meta, .hint {{ color:var(--muted); font-size:.9em; }}
details {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:8px 0; }}
summary {{ cursor:pointer; }} blockquote {{ border-left:3px solid var(--line); margin:8px 0; padding:2px 12px; color:var(--muted); }}
.badge {{ color:#fff; border-radius:10px; padding:1px 8px; font-size:.75em; white-space:nowrap; }}
table {{ border-collapse:collapse; width:100%; font-size:.88em; display:block; overflow-x:auto; }}
th, td {{ border:1px solid var(--line); padding:4px 8px; text-align:left; vertical-align:top; }}
.PASS {{ color:#059669; font-weight:bold; }} .FAIL {{ color:#dc2626; font-weight:bold; }}
.systems a {{ display:inline-block; border:1px solid var(--line); border-radius:8px; padding:6px 10px; margin:4px 4px 4px 0; text-decoration:none; color:var(--fg); background:var(--card); }}
a {{ color:#2563eb; }} code {{ background:var(--card); padding:1px 4px; border-radius:4px; }}
</style></head><body>
<h1>Superposition: what do we actually know?</h1>
<p class="lead">{question}</p>
<p class="hint">A portal for learning the debate, checking it against published results, and forming your own
questions. Every line expands. Slide version: <code>lessons/00 Quickstart - The Debate.md</code>.</p>
<div class="systems">{systems}</div>
<h2>1 · Who said what, when</h2>{timeline}
<p class="hint">Hover a point for the source. Kinds: foundations, methods (SAEs), evaluations, challenges, commentary.</p>
<h2>2 · Same words, different meanings</h2>{definitions}
<h2>3 · Claims, with their evidence</h2>
<p class="hint"><span class="badge" style="background:#059669">established</span> a published measurement ·
<span class="badge" style="background:#d97706">interpretation</span> an author's conclusion ·
<span class="badge" style="background:#7c3aed">open</span> not yet measured</p>{claims}
<h2>4 · Where they really disagree</h2>{disagreements}
<h2>5 · What reproduces here</h2>{results}
<h2>6 · Questions and hypotheses</h2>
<p class="hint">Each names the claims it would test and the experiment. Add yours with <code>/form-hypothesis</code>.</p>{hypotheses}
<h2>7 · Staged plan</h2>
<p class="hint">Compute and memory appear only where a source states them. Nothing beyond stage 0 has been run.</p>{plan}
<script>
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
const theme = {{paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)", font:{{color: dark ? "#e6edf3" : "#1f2328"}},
  xaxis:{{gridcolor: dark ? "#3d444d" : "#d1d9e0"}}, yaxis:{{gridcolor: dark ? "#3d444d" : "#d1d9e0"}}}};
for (const [div, traces, layout] of CHARTS) Plotly.newPlot(div, traces, {{...theme, ...layout}}, {{responsive:true, displaylogo:false}});
</script></body></html>
"""


def main() -> None:
    d = yaml.safe_load((ROOT / "docs" / "debate.yml").read_text(encoding="utf-8"))
    page = PAGE.format(
        question=esc(d["question"]),
        systems="".join(
            f'<a href="{esc(s["url"])}" target="_blank" rel="noopener"><b>{esc(s["name"])}</b>'
            f'<br><span class="meta">{esc(s["note"])}</span></a>'
            for s in d["systems"]
        ),  # fmt: skip
        timeline=timeline(d),
        definitions=definitions(d),
        claims=claims(d),
        disagreements="".join(
            details(f"<b>{esc(x['about'])}</b>", f"<p>{esc(x['text'])}</p>")
            for x in d["disagreements"]
        ),  # fmt: skip
        results=results(),
        hypotheses=hypotheses(d),
        plan=plan(d),
    )
    OUT.write_text(page, encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
