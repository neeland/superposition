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
ruff check . && ruff format --check src tests
pytest -q                                   # includes: lessons and README agree with reference/
kedro run --env smoke                       # every pipeline
python3 scripts/check_readmes.py            # folder READMEs match the code (also the pre-push hook)
python3 scripts/make_notebooks.py           # if notebooks changed (never edit the .ipynb)
python3 scripts/check_links.py              # 0 broken
python3 scripts/link_citations.py --check   # citations click through
```

## When results change

A change to a model, metric, data generation or seed moves published numbers. Then:

```bash
scripts/full_run.sh                    # kedro run at the reference setup, then:
                                       #   python3 scripts/freeze_reference.py   (reference/, figures, numbers)
                                       #   python3 scripts/build_docs.py         (docs/index.html)
git diff reference/ lessons/ README.md # review every number that moved
python3 scripts/push_to_hub.py --push  # republish models, datasets and the report (private unless --public)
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

- **GitHub owner placeholder:** notebook badges and workflow links use `OWNER/superposition` until the repository has a remote; replace it once (`grep -rn OWNER/superposition`).
- **Apple MPS:** the transformer trains on MPS by default; the toy models and SAEs stay on the CPU (a few hundred weights). Measured on an M1 Pro on 2026-11-12, with another training job sharing the machine: 69 ms per epoch on MPS and 44 ms on the CPU for the transformer, so `SUP_DEVICE=cpu` can be faster. float32 only: the loss floor is about 1e-7.
- **Long reference run:** the transformer pipeline is 40,000 full-batch epochs per seed (the paper's setup): about 30 to 45 minutes per seed on an M1 Pro. `logs/` holds run logs (git-ignored).
- **Stages 1 to 4 are not implemented:** the language-model experiments in `docs/debate.yml` are a plan; the `lm` extra in `pyproject.toml` lists their libraries only.
- **Already Clean:** the essay's code and companion paper are not public, so its numbers are recorded as NOT REPRODUCIBLE YET (`conf/base/parameters_benchmarks.yml`, `published`).
