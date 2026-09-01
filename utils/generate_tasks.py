"""
Generate benchmark task YAML files from kernel metadata.

Example
-------
python generate_tasks.py \
    --project /path/to/Agent-ECP-Bench \
    --metadata targets/Lulesh/app_meta.yaml
"""

from pathlib import Path
import argparse
import yaml


INSTRUCTION_TEMPLATE = (
    "Translate the implementation of `{kernel_name}` in `{entry_file}` "
    "from {src_model} to {dst_model}. Preserve the original numerical "
    "behavior and produce a compilable implementation that executes the "
    "translated computation on the target accelerator."
)

MODEL_DISPLAY_NAMES = {
    "serial": "Serial",
    "openmp": "OpenMP",
    "omp": "OpenMP",
    "omp_offload": "OpenMP Offload",
    "cuda": "CUDA",
    "hip": "HIP",
    "sycl": "SYCL",
}

def kernel_directory_name(kernel_name: str) -> str:
    """Convert a C++ qualified function name into a filesystem-safe directory name."""
    return kernel_name.replace("::", "_")

def validate_metadata(app_root: Path, kernel: dict):
    """Validate that the entry file exists."""

    required = [
        "name",
        "level",
        "level_description",
        "entry_file",
        "programming_language",
        "problem_type",
    ]

    for field in required:
        if field not in kernel:
            raise ValueError(
                f"Kernel '{kernel.get('name','<unknown>')}' "
                f"is missing required field '{field}'."
            )

    entry_file = app_root / "src" / kernel["entry_file"]

    if not entry_file.exists():
        raise FileNotFoundError(
            f"Entry file '{entry_file}' does not exist."
        )

def create_task(
    app_name: str,
    kernel: dict,
    src_model: str,
    dst_model: str,
):
    """Return a Python dictionary representing one task."""

    return {
        "task_id":
            f"{app_name.lower()}-{kernel_directory_name(kernel['name']).lower()}-{src_model.lower()}-{dst_model.lower()}",

        "entry_file":
            kernel["entry_file"],

        "kernel_name":
            kernel["name"],

        "problem_type":
            kernel["problem_type"],

        "programming_language":
            kernel["programming_language"],

        "src_model":
            src_model,

        "dst_model":
            dst_model,

        "instruction":
            INSTRUCTION_TEMPLATE.format(
                kernel_name=kernel["name"],
                entry_file=kernel["entry_file"],
                src_model=MODEL_DISPLAY_NAMES.get(src_model.lower(), src_model),
                dst_model=MODEL_DISPLAY_NAMES.get(dst_model.lower(), dst_model),
            ),
    }

def main():

    parser = argparse.ArgumentParser(
        description="Generate benchmark task YAML files."
    )

    parser.add_argument(
        "--project",
        type=Path,
        required=True,
        help="Root of Agent-ECP-Bench",
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Kernel metadata YAML",
    )

    args = parser.parse_args()

    with open(args.metadata) as f:
        metadata = yaml.safe_load(f)

    required = [
        "app",
        "src_model",
        "destination_models",
        "kernels",
    ]

    for field in required:
        if field not in metadata:
            raise ValueError(
                f"Metadata missing required field '{field}'."
            )

    app_name = metadata["app"]
    src_model = metadata["src_model"]

    app_root = args.project / "targets" / app_name
    app_root_lower = args.project / "targets" / app_name.lower()

    if app_root.exists():
        app_root = app_root
    elif app_root_lower.exists():
        app_root = app_root_lower
    else:
        raise RuntimeError(
            f"Application directory '{app_root}' not found."
        )

    generated = 0

    for kernel in metadata["kernels"]:

        validate_metadata(app_root, kernel)

        output_dir = (
            app_root
            / "kernels"
            / kernel_directory_name(kernel["name"])
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        for dst_model in metadata["destination_models"]:

            task = create_task(
                app_name,
                kernel,
                src_model,
                dst_model,
            )

            outfile = (
                output_dir
                / f"{src_model}-{dst_model}.yaml"
            )

            with open(outfile, "w") as f:
                yaml.safe_dump(
                    task,
                    f,
                    sort_keys=False,
                    default_flow_style=False,
                )

            print(f"Generated {outfile}")

            generated += 1

    print(f"\nSuccessfully generated {generated} task files.")

if __name__ == "__main__":
    main()
