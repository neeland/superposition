# `.vscode/`

One-click VS Code debugger configurations for every Kedro pipeline (`toy`, `sae`, `absorption`,
`probing`, `transformer`), the smoke suite, Stage 1 real LLM probing, and `pytest`.

```mermaid
flowchart LR
    launch["launch.json"] --> kedro["Kedro pipelines<br/>smoke · toy · sae · absorption · probing · transformer"]
    launch --> lm["scripts/run_stage1_lm.py"]
    launch --> tests["pytest -q"]
```

- `launch.json` — VS Code `debugpy` launch configurations using the workspace `.venv`.
