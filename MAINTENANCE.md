# Maintenance

How this repo stays correct. Agent rules: [AGENTS.md](./AGENTS.md). History: [CHANGELOG.md](./CHANGELOG.md).

## On every commit

1. **Changelog:** add a line under `Unreleased` in [CHANGELOG.md](./CHANGELOG.md) (rules at its top). CI fails a pull request that does not touch it.
2. **This file:** update it in the same commit when a workflow, script, check or known issue below changes.
3. **Documentation travels with the code:** a change to a model, loss, metric or training setting updates its docstring, its `conf/base/parameters_*.yml` comment and its lesson (Core ideas panel) in the same commit. Deviations from the benchmark paper are stated with their reason.
4. **No hand-typed results:** numbers in lessons and the README are `<!--r:key-->` markers filled from `reference/` by `scripts/fill_results.py`.
5. **Sourced claims:** a new claim in `docs/debate.yml` carries a quote copied from fetched text, its source and a status (AGENTS.md §1).
6. **Checks pass:**

```bash
scripts/check.sh                           # runs all gates below (PowerShell: scripts/check.ps1)
ruff check . && ruff format --check src tests
pytest -q                                   # includes: reference agreement & transparent PNGs
kedro run --env smoke                       # every pipeline (toy, sae, probing, absorption, transformer)
python3 scripts/check_readmes.py            # folder READMEs match the code (also the pre-push hook)
python3 scripts/make_notebooks.py           # if notebooks changed (never edit the .ipynb)
python3 scripts/check_links.py              # 0 broken
python3 scripts/hf_sources.py --check       # pinned Hub repos, hf.co/papers pages, Hub links
python3 scripts/link_citations.py --check   # citations click through
```

## When results change

A change to a model, metric, data generation or seed moves published numbers. Then:

```bash
scripts/full_run.sh                    # kedro run at the reference setup, then:
                                       #   python3 scripts/freeze_reference.py   (reference/, figures, numbers)
                                       #   python3 scripts/build_docs.py         (docs/index.html)
git diff reference/ lessons/ README.md # review every number that moved
python3 scripts/push_to_hub.py --push --collection  # republish + sync Hub community Collection (private unless --public)
```

`scripts/freeze_reference.py` refuses a run that is not the reference setup. One pipeline is enough when only it changed (`kedro run --pipeline transformer`, then freeze). Say in the changelog which numbers moved and why. A PASS that turns into a FAIL is reported, never tuned away.

| File in `reference/` | Holds |
| --- | --- |
| `metrics.csv` | every metric of every model |
| `reconciliation.csv` | paper value, this repo's value, tolerance, PASS/FAIL, source |
| `<pipeline>_findings.csv` | which gaps between methods are real; per-model findings |
| `environment.json` | date, commit, device, package version and dependency versions of the freeze |

## Routine upkeep

| Task | How |
| --- | --- |
| New question or claim | `/form-hypothesis <question>`; then `python3 scripts/build_docs.py` |
| Add a paper | `/build-research-benchmark-wiki <paper>`; steps in [AGENTS.md](./AGENTS.md) §4 |
| Refresh lessons (links, newer papers) | `/refresh-lessons`; [`lesson-refresh.yml`](./.github/workflows/lesson-refresh.yml) opens a PR monthly |
| Refactor check (after extending code, before a release) | `/refactor-check` |
| Notebooks match the pipelines | CI executes every notebook in smoke mode; regenerate with `scripts/make_notebooks.py` |
| Research library (local) | `python scripts/research.py fetch`, `index`, `search "..."`, `status` |
| Update vendored agent skills | `scripts/update_*_skills.sh` (each with a `.ps1` twin); review the diff: skills are instructions agents follow |
| Wiki and slides | generated on merge to `main` (`wiki-sync.yml`, `slides.yml`); never edit the wiki |

## Known issues

- **Apple MPS:** the transformer trains on MPS by default; the toy models and SAEs stay on the CPU (a few hundred weights). Measured on an M1 Pro: ~19 ms/epoch on MPS (unloaded) vs ~28–44 ms/epoch on CPU for the transformer. float32 only: the loss floor is about 1e-7.
- **Long reference run:** the transformer pipeline is 40,000 full-batch epochs per seed (the paper's setup): about 30 to 45 minutes per model on MPS. `logs/` holds run logs (git-ignored).
- **Stages 1 to 4 at large LM scale:** Stage-1 pilots on ungated `EleutherAI/pythia-70m-deduped` (Layer 3, 4 public SAEBench SAEs, 5 NLP tasks) and `openai-community/gpt2` (Layer 8 `resid_post`, OpenAI TopK 32k & 128k SAEs, run on Google Colab Tesla T4 via `scripts/colab_run.sh`) are frozen in `reference/stage1_pythia70m/` and `reference/stage1_gpt2/`. Note: `gpt2-small-res-jb-feature-splitting` (`resid_pre`) SAEs require TransformerLens activation normalization (`fold_ln`/norm scaling) rather than raw Hugging Face `hidden_states`, so `stage1_splitting` is left unfrozen until TransformerLens extraction is wired in. Larger Gemma-2-2B / Gemma-2-9B runs (Stages 1–3) are scripted (`scripts/run_stage1_lm.py`, `scripts/colab_run.sh`, `scripts/sagemaker_stage1.sh`, dry-run checked) and ready for Colab GPU or AWS SageMaker, not yet run on AWS billing. Stage 4 remains blocked on Goodfire's companion paper.
- **Transformer against the paper:** test accuracy reconciles, but our three seeds grok at epochs 15,600 to 21,800 (the paper: "around 10,000") and their clean-neuron shares spread from 51% to 95% (the paper's one run: 84.6%), so that PASS rests on a wide 2-sd tolerance. Not yet checked: float64, the authors' Adam betas and initialisation (their code is public). More seeds would narrow the tolerance.
- **SAE on the transformer's neurons** is untuned (256 latents, k = 8, no auxiliary loss): 52 to 63 latents stay alive. `clean_latent_share` describes this dictionary, not SAEs in general.
- **Already Clean:** the essay's code and companion paper are not public, so its numbers are recorded as NOT REPRODUCIBLE YET (`conf/base/parameters_benchmarks.yml`, `published`).
