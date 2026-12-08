# `scripts/`

Every login and core task as a script. Python scripts run on any OS; every shell script has a
PowerShell twin.

```mermaid
flowchart TD
    subgraph run["Run and freeze"]
        setup["setup.sh / setup.ps1"] --> full_run["full_run.sh / full_run.ps1"]
        full_run --> freeze_reference["freeze_reference.py"]
        freeze_reference --> export_figures["export_figures.py"]
        freeze_reference --> fill_results["fill_results.py"]
        full_run --> build_docs["build_docs.py"]
        build_docs --> push_to_hub["push_to_hub.py"]
    end
    subgraph systems["Systems"]
        login["login.sh / login.ps1<br/>hf, colab, aws, wandb"]
        mlflow_ui["mlflow_ui.sh / mlflow_ui.ps1"]
        stage1["run_stage1_lm.py<br/>colab_run.sh / colab_run.ps1 → _colab_remote.py<br/>sagemaker_stage1.sh / sagemaker_stage1.ps1"]
    end
    subgraph content["Lessons, notebooks, wiki"]
        make_notebooks["make_notebooks.py"]
        build_wiki["build_wiki.py"]
        fix_math["fix_math.py"]
        link_citations["link_citations.py"]
        check_links["check_links.py"]
        research["research.py"]
    end
    subgraph upkeep["Upkeep"]
        check["check.sh / check.ps1"]
        hf_sources["hf_sources.py"]
        check_readmes["check_readmes.py"]
        install_hooks["install_hooks.sh / install_hooks.ps1"]
        skills["update_exa_skills · update_hf_skills · update_research_skills · update_janestreet_skills<br/>update_kedro_skills · update_aws_skills · update_wandb_skills · update_mlflow_skills · update_pytorch_skills · update_colab_skills<br/>(.sh and .ps1, sharing _skills.ps1)"]
    end
```

| Script | Does |
| --- | --- |
| `setup.sh`, `setup.ps1` | virtual environment, install, git hooks, `.env` |
| `full_run.sh`, `full_run.ps1` | every pipeline at the reference setup, freeze, rebuild the report |
| `freeze_reference.py` | latest reference run → `reference/`, then figures and numbers |
| `export_figures.py` | copies the lesson figures from the run |
| `fill_results.py` | fills every number in the lessons and README from `reference/` (`--check` in CI) |
| `build_docs.py` | `docs/debate.yml` + `reference/` → `docs/index.html` |
| `push_to_hub.py` | publishes the frozen run to Hugging Face: models, datasets, Space and a community Collection (`--collection`) with `arxiv:` & Hub backlinks (dry run unless `--push`) |
| `hf_sources.py` | verifies pinned Hub models/datasets, `hf.co/papers` pages, community repos citing each paper, and every Hub link in `Papers and Models.md` (`--check` in CI) |
| `login.sh`, `login.ps1` | log in to Hugging Face, Google Colab CLI, AWS or W&B from `.env` |
| `mlflow_ui.sh`, `mlflow_ui.ps1` | MLflow UI on port 5000 |
| `run_stage1_lm.py` | Stage 1 real LLM probing benchmark (Pythia / GPT-2 / Gemma-2-2B: dense, neuron poles, beta-VAE, public SAEs) |
| `colab_run.sh`, `colab_run.ps1` | scaled-out Google Colab GPU runner via `google-colab-cli` (packages local checkout, runs `_colab_remote.py`, downloads reports, stops VM) |
| `_colab_remote.py` | remote Python driver executed inside a Google Colab VM by `colab_run.sh` / `.ps1` |
| `sagemaker_stage1.sh`, `sagemaker_stage1.ps1` | AWS SageMaker launcher for Stage 1 (dry-run cost/identity check by default) |
| `make_notebooks.py` | generates `notebooks/` |
| `build_wiki.py` | builds the wiki from README and lessons (run by `wiki-sync.yml`) |
| `fix_math.py` | GitHub-safe LaTeX (`--github` renders through GitHub's API) |
| `link_citations.py` | links each `[N]` to the paper (`--check` in CI) |
| `check_links.py` | checks every link in the Markdown |
| `research.py` | local library of every cited paper, full-text search (`data/12_research/`) |
| `check.sh`, `check.ps1` | runs every quality gate: ruff, pytest (including reference agreement & transparent PNGs), READMEs, links, citations |
| `check_readmes.py` | every folder's README matches its code (pre-push hook and CI) |
| `install_hooks.sh`, `install_hooks.ps1` | enable the hooks in `.githooks/` (once per clone) |
| `update_exa_skills.sh`, `update_hf_skills.sh`, `update_research_skills.sh`, `update_janestreet_skills.sh`, `update_kedro_skills.sh`, `update_aws_skills.sh`, `update_wandb_skills.sh`, `update_mlflow_skills.sh`, `update_pytorch_skills.sh`, `update_colab_skills.sh` and their `.ps1` twins (`update_exa_skills.ps1`, `update_hf_skills.ps1`, `update_research_skills.ps1`, `update_janestreet_skills.ps1`, `update_kedro_skills.ps1`, `update_aws_skills.ps1`, `update_wandb_skills.ps1`, `update_mlflow_skills.ps1`, `update_pytorch_skills.ps1`, `update_colab_skills.ps1`) | re-vendor agent skills into `.claude/skills/` |
| `_skills.ps1` | helpers shared by the PowerShell skill scripts |
