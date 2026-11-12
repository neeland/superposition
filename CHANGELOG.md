# Changelog

Rules (enforced for pull requests by CI, see [MAINTENANCE.md](./MAINTENANCE.md)):

- Every commit that changes code, configuration, results or lessons adds one line under `Unreleased`, in the section that fits: **Results** (a published number moved: say which, from what to what, and why), **Added**, **Changed**, **Fixed**.
- One line per change, written for a reader of the lessons, most important first.
- On a release, rename `Unreleased` to the version and date, and start a new `Unreleased`.

## Unreleased

### Results
- First reference run (version 0.1.0). Toy: linear and dense models represent 5.0 of 20 features (PASS against Elhage et al. 2022); sparse 9.2, very sparse 11.8. Transformer: test accuracy 100% over 3 seeds (PASS against Nanda et al. 2023); clean neurons 73.0% (sd 22.3%) against the paper's 84.6% (PASS only under a wide 2-sd tolerance); grokking at epochs 15,600 to 21,800, later than the paper.

### Added
- Initial toolkit, set up after `deep-actuarial-science`: Kedro pipelines `toy` (Elhage et al. 2022), `sae` (ReLU, TopK and the neuron basis, scored against true features), `probing` (dense against k-sparse probes under covariate shift) and `transformer` (Nanda et al. 2023: grokking, Fourier features, clean neurons against clean SAE latents), each reconciled to a published value where one exists.
- `docs/debate.yml`: the debate as data (sources, definitions, claims with quotes and status, disagreements, hypotheses, a staged AWS plan), rendered to the report `docs/index.html` by `scripts/build_docs.py`; lesson 00 is its slide version.
- Lessons 00 to 04, generated notebooks, `Papers and Models.md`.
- `AuditHook`: seconds and output sizes of every pipeline step (`data/08_reporting/audit.csv`, MLflow).
- `scripts/push_to_hub.py`: publishes the frozen run to Hugging Face (models, datasets, the report as a Space).
- Vendored agent skills: Exa, Hugging Face, Orchestra AI Research Skills, K-Dense Scientific Agent Skills, Kedro, AWS, W&B; project skills `form-hypothesis`, `build-research-benchmark-wiki`, `build-lesson`, `refresh-lessons`, `refactor-check`.
