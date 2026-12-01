"""Compile the Iris pipeline to a KFP v2 (IR) YAML for OpenShift AI import.

Two equivalent ways to compile (both produce byte-identical YAML):

    # via this script (adds src/ to sys.path, validates the IR output):
    python compile_pipeline.py

    # via the KFP CLI (iris_pipeline.py bootstraps its own import path):
    kfp dsl compile --py iris_pipeline.py --output iris_pipeline.yaml

Requires kfp>=2.14.3 (RHOAI 3.5 compatibility) on Python 3.11+.
"""

from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(os.path.dirname(_HERE))
if _SRC not in sys.path:
    sys.path.append(_SRC)

from kfp import compiler  # noqa: E402

from pipeline.model_training.iris_pipeline import PIPELINE_NAME, iris_pipeline  # noqa: E402

DEFAULT_OUTPUT = os.path.join(_HERE, "iris_pipeline.yaml")


def compile_pipeline(output_path: str = DEFAULT_OUTPUT) -> str:
    """Compile :func:`iris_pipeline` to *output_path* (KFP v2 IR YAML)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=iris_pipeline,
        package_path=output_path,
    )
    size = os.path.getsize(output_path)
    print(f"compiled {PIPELINE_NAME} -> {output_path} ({size} bytes)")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o", "--output",
        default=DEFAULT_OUTPUT,
        help=f"output YAML path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()
    output = compile_pipeline(args.output)

    # Sanity check: the compiled file must be a valid KFP v2 IR document.
    # KFP 2.16+ emits a second YAML document (platforms.kubernetes config)
    # alongside the pipeline definition; parse only the first document.
    import yaml

    with open(output, encoding="utf-8") as handle:
        doc = next(iter(yaml.safe_load_all(handle)))
    # KFP v2 IR: top-level keys are components/deploymentSpec/pipelineInfo/root/
    # schemaVersion/sdkVersion (there is no `kind` field).
    if not doc.get("pipelineInfo") or not doc.get("schemaVersion"):
        print(
            "WARNING: compiled YAML does not look like KFP v2 IR "
            f"(keys: {sorted(doc.keys())[:8]})",
            file=sys.stderr,
        )
        return 2
    print(
        f"OK: pipeline={doc['pipelineInfo'].get('name')}, "
        f"sdkVersion={doc.get('sdkVersion')}, schemaVersion={doc.get('schemaVersion')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
