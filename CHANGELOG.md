# Changelog

Rules (enforced for pull requests by CI, see [MAINTENANCE.md](./MAINTENANCE.md)):

- Every commit that changes code, configuration, results or lessons adds one line under `Unreleased`, in the section that fits: **Results** (a published number moved: say which, from what to what, and why), **Added**, **Changed**, **Fixed**.
- One line per change, written for a reader of the lessons, most important first.
- On a release, rename `Unreleased` to the version and date, and start a new `Unreleased`.

## Unreleased

### Results
- Deep research expansion (H2, H3, H4, H7, H8, H9 + Stage-1 Pythia-70M pilot): all 4 original published benchmarks remain PASS. New findings: (1) `beta_vae` achieves the lowest coding rate (8.6 bits, EV 0.991) yet trails sparse dictionaries in ground-truth MCC (0.902 vs TopK 1.000, real Holm-adjusted gap) and cross-seed overlap (42.1% on `sae`, 5.0% on `abs`); (2) `batch_topk_k1` closes the OOD probing gap to `dense_probe` (0.675 vs 0.676, not distinguishable) where fixed `sae_k1` drops to 0.639; (3) on hierarchical features (`absorption`), `abs_topk` (80.4%) and `abs_jumprelu` (75.0%) suffer severe feature absorption while `abs_batch_topk` (10.1%) and `abs_matryoshka` (15.0%, parent MCC 0.904) curb it; (4) squeezing the transformer MLP (`squeeze_64`, `squeeze_16`) breaks grokking into memorization (29.3% / 28.7% test accuracy, 1.0% / 0.0% clean neurons); (5) Stage-1 Pythia-70M-deduped pilot (Layer 3, 5 NLP tasks, 4 public SAEBench SAEs + beta-VAE + both-poles neurons): `dense_probe` leads OOD (0.910), followed by `saebench_topk_k16` (0.898) and `neuron_k16` (0.885).
- First reference run (version 0.1.0). Toy: linear and dense models represent 5.0 of 20 features (PASS against Elhage et al. 2022); sparse 9.2, very sparse 11.8. Transformer: test accuracy 100% over 3 seeds (PASS against Nanda et al. 2023); clean neurons 73.0% (sd 22.3%) against the paper's 84.6% (PASS only under a wide 2-sd tolerance); grokking at epochs 15,600 to 21,800, later than the paper.

### Added
- Hugging Face Hub community linking (modeled on `ontologies`): added `scripts/hf_sources.py` (verifies pinned Hub revisions, `hf.co/papers` pages, community repos citing each paper, and all Hub links; wired into `link-check.yml`), pinned Stage-1 Hub models/datasets in `conf/base/parameters_stage1.yml`, added `hf.co/papers` + "Candidates on the Hub" to `Papers and Models.md`, and upgraded `scripts/push_to_hub.py` + `docs/index.html` with `arxiv:` tags, `base_model`/`datasets` card metadata, smoke-weight push guard, and a Hub Collection (`--collection`) linking our repos alongside community models/datasets.
- Vendored Jane Street `socratic-tutor` skill (`scripts/update_janestreet_skills.sh` / `.ps1`) and fetched + full-text indexed 17 open-access arXiv papers (`scripts/research.py`), adding 11 verified sources, 2 definitions (`Identifiability`, `Rate-Distortion`), claims C11–C17 and hypotheses H7–H9 to `docs/debate.yml` and `Papers and Models.md`.
- Correlated and hierarchical toy models (`correlated`, `hierarchical`, H3/H8) with within/across-group interference in `models/toy.py` and `pipelines/toy`.
- Modern SAE architectures (`batch_topk`, `jumprelu`, `matryoshka`) and a continuous Gaussian `beta_vae` baseline in `models/sae.py`, plus cross-seed stability (`seed_mcc`, `shared_fraction`), MDL coding rate (`coding_bits`), Rate-Distortion plots, and the `absorption` Kedro pipeline (H7–H9).
- Both-poles neuron probing (`neuron_poles_k1`, H4) and modern-dictionary probes in `pipelines/probing`; transformer MLP squeeze models (`squeeze_64`, `squeeze_16`, H2) in `pipelines/transformer`.
- Lesson `05 VAEs to Modern SAEs.md`, notebook `05_vaes_to_modern_saes.ipynb`, Stage-1 real LLM benchmark `scripts/run_stage1_lm.py` (frozen Pythia-70M pilot in `reference/stage1_pythia70m/`), and dry-run-safe AWS SageMaker launcher `scripts/sagemaker_stage1.sh` / `.ps1`.
- Project infrastructure: `.vscode/launch.json` debugger runners for all pipelines, Data Catalog-backed `notebook.py`, `.omc/wiki/`, `scripts/check.sh` / `.ps1`, transparent PNG verification in `tests/test_core.py`, Entire session tracking (`.entire/`), and private GitHub remote `neeland/superposition`.
- Initial toolkit, set up after `deep-actuarial-science`: Kedro pipelines `toy` (Elhage et al. 2022), `sae` (ReLU, TopK and the neuron basis, scored against true features), `probing` (dense against k-sparse probes under covariate shift) and `transformer` (Nanda et al. 2023: grokking, Fourier features, clean neurons against clean SAE latents), each reconciled to a published value where one exists.
- `docs/debate.yml`: the debate as data (sources, definitions, claims with quotes and status, disagreements, hypotheses, a staged AWS plan), rendered to the report `docs/index.html` by `scripts/build_docs.py`; lesson 00 is its slide version.
- Lessons 00 to 04, generated notebooks, `Papers and Models.md`.
- `AuditHook`: seconds and output sizes of every pipeline step (`data/08_reporting/audit.csv`, MLflow).
- `scripts/push_to_hub.py`: publishes the frozen run to Hugging Face (models, datasets, the report as a Space).
- Vendored agent skills: Exa, Hugging Face, Orchestra AI Research Skills, K-Dense Scientific Agent Skills, Kedro, AWS, W&B; project skills `form-hypothesis`, `build-research-benchmark-wiki`, `build-lesson`, `refresh-lessons`, `refactor-check`.
