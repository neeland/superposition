---
name: form-hypothesis
description: Turn a question about superposition, sparse autoencoders, probing or neuron interpretability into a sourced entry in the debate map - find what has been published with Exa and the Hugging Face papers skill, record each claim with a copied quote, its source and a status (established, interpretation, open), then write the hypothesis and the experiment that would test it into docs/debate.yml and rebuild the report. Use when asked to investigate a question, form or test a hypothesis, check whether a claim is supported, add a paper or claim to the debate, or decide what experiment to run next.
argument-hint: <question or claim>
---

# Form a hypothesis

**Goal:** question → what is already measured (with quotes) → what is not → a hypothesis that
names the claims it tests and an experiment that could move them. Read `AGENTS.md` §1 first:
never cite from memory, never claim a run that did not happen.

## 1. Sharpen the question (no tools)

- State it so that an experiment could answer it. Name the unit (neuron, SAE latent, dense
  direction), the model, the metric and the comparison.
- Check `docs/debate.yml`: is it already a claim or hypothesis? Then extend that entry.
- Check the definitions there: if the question uses "superposition", "feature" or "useful",
  say which reading it means.

## 2. Find what is published

```bash
set -a && . ./.env && set +a          # EXA_API_KEY, HF_TOKEN; never print them
```

- `exa-search` (type `auto`, or `deep` for a survey) with `includeDomains` arxiv.org,
  transformer-circuits.pub, alignmentforum.org, lesswrong.com, openreview.net, github.com;
  then `exa-contents` with `text` to read the passage. Save fetched text in the scratchpad.
- `huggingface-papers` for an arXiv id's metadata, linked models, datasets and code.
- `literature-review` and `scientific-critical-thinking` for method; `rigor-reviewer` to
  attack your own reading before writing it down.
- Search for the strongest evidence **against** the answer you expect.

## 3. Record claims (`docs/debate.yml`)

For each relevant finding add a `claims` entry: `id`, `claim` (one sentence), `who` (a key of
`sources`; add the source with cite, url, date, kind, code), `status`, `quote` (copied from the
fetched text), `where` (section, table or figure, and caveats such as "informal", "one run",
"internal data"). Status: `established` = a published measurement; `interpretation` = an
author's conclusion; `open` = not measured.

## 4. Write the hypothesis

`hypotheses` entry: `id`, `question`, `tests` (claim ids), `experiment` (pipeline, namespaces,
metric, the paired comparison and its units), `stage` (0 = runs here; 1 to 4 = AWS). A good
hypothesis says what result would count against it.

- Stage 0: implement it as a namespace (`AGENTS.md` §4) and run `kedro run --env smoke` first.
  A long or cloud run needs the user's go-ahead.
- Later stages: add what it needs to `stages` (models, data, code, metric, controls, limits).
  Give compute or memory only where a source states it.

## 5. Rebuild and report

```bash
python3 scripts/build_docs.py && pytest -q
```

Report: the question as sharpened, claims added (with status), the evidence against, the
hypothesis, and the next experiment with its cost. Say plainly what is still unknown.
