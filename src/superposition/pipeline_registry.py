"""Pipelines: `toy`, `sae`, `probing`, `transformer`.

Each model is a namespace inside its pipeline, so you can run one model:

    kedro run --pipeline toy --namespaces dense,sparse
"""

from kedro.pipeline import Pipeline

from superposition.pipelines import absorption, probing, sae, toy, transformer


def register_pipelines() -> dict[str, Pipeline]:
    pipes = {
        "toy": toy.create_pipeline(),
        "sae": sae.create_pipeline(),
        "probing": probing.create_pipeline(),
        "absorption": absorption.create_pipeline(),
        "transformer": transformer.create_pipeline(),
    }
    # toy -> sae -> probing and toy -> absorption share datasets (Kedro orders them);
    # transformer is independent.
    pipes["__default__"] = sum(pipes.values(), Pipeline([]))
    return pipes
