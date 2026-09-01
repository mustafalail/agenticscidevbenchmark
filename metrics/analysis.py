import pandas as pd
import numpy as np
import yaml
import re
import json
import os
from pathlib import Path
import argparse
import sqlite3
from datetime import datetime

def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze benchmark results and compute metrics."
    )

    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to the benchmark JSONL results file.",
    )

    parser.add_argument(
        "--hardware-config",
        type=Path,
        required=True,
        help="Path to the hardware configuration YAML file.",
    )

    parser.add_argument(
        "--log-directory",
        type=Path,
        required=True,
        help="Path to the results log directory.",
    )

    parser.add_argument(
        "--agent-meta",
        type=Path,
        required=True,
        help="Path to the agent_meta.yaml.",
    )

    # parser.add_argument(
    #     "--cpu-diagnostic-file",
    #     type=str,
    #     default=None,
    #     help="Path to the CPU diagnostics report (e.g., perf report).",
    # )

    # parser.add_argument(
    #     "--gpu_sqlite_file",
    #     type=str,
    #     default=None,
    #     help="Path to the GPU diagnostics sqlite report (e.g., Nsight report).",
    # )

    # parser.add_argument(
    #     "--gpu_power_csv",
    #     type=str,
    #     default=None,
    #     help="Path to the GPU diagnostics csv report.",
    # )

    return parser.parse_args()


def extract_table_value(stdout: str, row_name: str, column_name: str):
    lines = stdout.splitlines()

    # Find header line
    header_idx = None
    for i, line in enumerate(lines):
        if "Timer" in line and "Cumulative" in line:
            header_idx = i
            break

    if header_idx is None:
        return None

    # Build column names from the multi-line header
    header1 = re.split(r"\s{2,}", lines[header_idx].strip())
    header2 = re.split(r"\s{2,}", lines[header_idx + 1].strip())
    header3 = re.split(r"\s{2,}", lines[header_idx + 2].strip())

    columns = [
        "name",
        "calls",
        "min",
        "avg",
        "max",
        "stddev",
        "efficiency",
    ]

    try:
        column_index = columns.index(column_name.lower())
    except ValueError:
        raise ValueError(f"Unknown table column '{column_name}'")

    # Parse table rows
    for line in lines[header_idx + 3:]:
        parts = re.split(r"\s{2,}", line.strip())

        if len(parts) < len(columns):
            continue

        if parts[0].lower() == row_name.lower():
            return float(parts[column_index])

    return None

def extract_key_value(stdout: str, key: str):
    pattern = rf"{re.escape(key)}[\s:=]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
    match = re.search(pattern, stdout, re.IGNORECASE)

    if match:
        return float(match.group(1))

    return None

def extract_app_metrics(row):
    with open(row["app_meta"], "r") as f:
        app_meta = yaml.safe_load(f)

    stdout = row["stdout"]

    outputs = app_meta["outputs"]

    for metric_name, config in outputs.items():

        metric_type = config["type"]

        if metric_type == "key_value":
            value = extract_key_value(
                stdout,
                config["key"]
            )

        elif metric_type == "table":
            value = extract_table_value(
                stdout,
                config["row"],
                config["column"]
            )

        else:
            raise ValueError(
                f"Unknown metric extraction type '{metric_type}'"
            )

        row["app_execution_metrics"][metric_name] = value
        row[metric_name] = value

        print(f"{metric_name}: {value}")

    print()

    return row

def regex_metric_value(metric_key: str, stdout: str):
    # pattern = rf"{re.escape(metric_key)}\s*=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
    pattern = rf"{re.escape(metric_key)}[\s:=]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
    match = re.search(pattern, stdout, re.IGNORECASE)
    metric = np.nan
    if match:
        metric = float(match.group(1))

    return metric

def add_source_stdout(row, serial_stdouts: dict):
    stdouts_key = (row['app_name'], row['scale'])
    serial_stdout = serial_stdouts.get(stdouts_key)
    row['source_stdout'] = serial_stdout

    return row

def regex_metric_string(metric_key: str, stdout: str):
    # pattern = rf"{re.escape(metric_key)}\s*=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)"
    pattern = rf"{re.escape(metric_key)}\s*(.*)"
    match = re.search(pattern, stdout, re.IGNORECASE)

    if match:
        return match.group(1)
    return None

def compute_correctness(row):
    # if(row['did_run'] == false):
    #     row['bench_metrics']['is_correct'] = False
    #     row['is_correct'] = False

    #     return row

    meta_file = row['app_meta']
    with open(meta_file, 'r') as f:
        app_meta_data = yaml.safe_load(f)

    correctness_params = app_meta_data['correctness_params']
    validation_strategy = app_meta_data['validation_strategy']
    tolerance_value = float(app_meta_data.get("numerical_tolerance", 1e-7))

    stdout = row['stdout']
    source_stdout = row['source_stdout']
    is_correct = True

    if validation_strategy == 'string_match':
        for string in correctness_params:
            fail_match = regex_metric_string(string, stdout)
            if fail_match:
                is_correct = False
                break

        row['bench_metrics']['is_correct'] = is_correct
        row['is_correct'] = is_correct
    else:
        is_correct = True
        for param in correctness_params:
            correctness_value = regex_metric_value(param, stdout)
            source_correctness_value = regex_metric_value(param, source_stdout)
            correctness_ratio = abs(correctness_value - source_correctness_value)
            if correctness_ratio >= tolerance_value:
                is_correct = False
                break

        row['bench_metrics']['is_correct'] = is_correct
        row['is_correct'] = is_correct

    return row

def compute_bench_metrics(row, serial_baselines: dict):
    baseline_key = (row['app_name'], row['scale'])
    serial_time = serial_baselines.get(baseline_key)

    if not serial_time:
        row['bench_metrics']['speedup'] = np.nan
        row['bench_metrics']['efficiency'] = np.nan
        return row

    # Calculate speedup
    row['bench_metrics']['speedup'] = serial_time / row['time_to_solution_sec']
    row['speedup'] = row['bench_metrics']['speedup']

    # Calculate efficiency based on the programming model
    model = row['programming_model']

    if model == 'omp':
        row['bench_metrics']['efficiency'] = row['bench_metrics']['speedup'] / row['num_threads']
    elif model in ['omp_offload', 'cuda']:
        row['bench_metrics']['efficiency'] = row['bench_metrics']['speedup'] / row['num_gpus_used'] if row['num_gpus_used'] > 0 else row['bench_metrics']['speedup']
    else:
        row['bench_metrics']['efficiency'] = np.nan

    row['efficiency'] = row['bench_metrics']['efficiency']

    return row

def parse_cpu_metrics(filename):
    # no bandwidth or energy info for cpus since it is less accessible
    metrics = {
        "peak_cpu_memory_gb": np.nan,
    }

    if not os.path.exists(filename):
        return metrics

    with open(filename) as f:
        text = f.read()

    m = re.search(
            r"Maximum resident set size\s*\(kbytes\):\s*(\d+)",
            text
        )
    if m:
        metrics["peak_cpu_memory_gb"] = int(m.group(1)) / (1024 ** 2)

    return metrics

def parse_nvidia_metrics(sqlite_file, power_csv=None):
    metrics = {
        "peak_gpu_memory_gb": np.nan,
        "avg_gpu_power_w": np.nan,
        "peak_gpu_power_w": np.nan,
        "gpu_energy_j": np.nan,
        "kernel_time_sec": np.nan,
        "memcpy_time_sec": np.nan,
        "num_kernel_launches": np.nan,
        "num_gpus_used": np.nan,
        # "gpu_memory_bandwidth_gb": np.nan,
    }

    #
    # Parse GPU power / memory log
    #
    if power_csv.exists():

        df = pd.read_csv(power_csv)
        df.columns = df.columns.str.strip()

        df["memory.used [MiB]"] = (
            df["memory.used [MiB]"]
                .str.replace(" MiB", "", regex=False)
                .astype(float)
        )

        df["power.draw [W]"] = (
            df["power.draw [W]"]
                .str.replace(" W", "", regex=False)
                .astype(float)
        )

        df["utilization.gpu [%]"] = (
            df["utilization.gpu [%]"]
                .str.replace(" %", "", regex=False)
                .astype(float)
        )

        df["timestamp"] = pd.to_datetime(df["timestamp"])

        time_sec = (
            df["timestamp"] - df["timestamp"].iloc[0]
        ).dt.total_seconds()

        if "memory.used [MiB]" in df.columns:
            metrics["peak_gpu_memory_gb"] = (
                df["memory.used [MiB]"].max() / 1024.0
            )

        if "power.draw [W]" in df.columns:
            power = df["power.draw [W]"]

            metrics["avg_gpu_power_w"] = power.mean()
            metrics["peak_gpu_power_w"] = power.max()

            sample_period = (
                df["timestamp"]
                .diff()
                .dt.total_seconds()
                .median()
            )

            # metrics["gpu_energy_j"] = power.sum() * sample_period
            metrics["gpu_energy_j"] = np.trapezoid(
                y=power.to_numpy(),
                x=time_sec.to_numpy()
            )

    #
    # Parse Nsight SQLite
    #
    if sqlite_file.exists():

        conn = sqlite3.connect(sqlite_file)
        cursor = conn.cursor()

        #
        # Number of kernel launches
        #
        try:
            cursor.execute("""
                SELECT COUNT(*)
                FROM CUPTI_ACTIVITY_KIND_KERNEL
            """)
            metrics["num_kernel_launches"] = cursor.fetchone()[0]
        except:
            pass

        #
        # Total kernel execution time
        #
        try:
            cursor.execute("""
                SELECT SUM(end - start)
                FROM CUPTI_ACTIVITY_KIND_KERNEL
            """)
            ns = cursor.fetchone()[0]

            if ns is not None:
                metrics["kernel_time_sec"] = ns / 1e9
        except:
            pass

        #
        # Total memcpy time
        #
        try:
            cursor.execute("""
                SELECT SUM(end - start)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY
            """)
            ns = cursor.fetchone()[0]

            if ns is not None:
                metrics["memcpy_time_sec"] = ns / 1e9
        except:
            pass

        try:
            cursor.execute("""
                SELECT COUNT(DISTINCT deviceId)
                FROM CUPTI_ACTIVITY_KIND_KERNEL;
            """)
            ns = cursor.fetchone()[0]

            if ns is not None:
                metrics["num_gpus_used"] = ns
            else:
                metrics["num_gpus_used"] = 0

        except:
            pass

        conn.close()

    return metrics

def kernel_directory_name(kernel_name: str) -> str:
    """Convert a C++ qualified function name into a filesystem-safe directory name."""
    return kernel_name.replace("::", "_")

def compute_resource_metrics(row, log_directory):
    model = row["programming_model"]

    # Initialize everything
    row["diagnostics"] = {
        # Memory
        "peak_cpu_memory_gb": np.nan,
        "peak_gpu_memory_gb": np.nan,
        # "gpu_memory_bandwidth_gbs": np.nan,

        # Resource usage
        "allocated_cpu_core_hours": np.nan,
        "allocated_gpu_hours": np.nan,
        "used_cpu_core_hours": np.nan,
        "used_gpu_hours": np.nan,
        "num_gpus_used": np.nan,
        "num_cpus_used": np.nan,

        # GPU-specific
        "avg_gpu_power_w": np.nan,
        "peak_gpu_power_w": np.nan,
        "gpu_energy_j": np.nan,
        "kernel_time_sec": np.nan,
        "memcpy_time_sec": np.nan,
        "num_kernel_launches": np.nan,
        "gpu_compute_fraction": np.nan,
    }

    meta_file = row['app_meta']
    with open(meta_file, 'r') as f:
        app_meta_data = yaml.safe_load(f)

    if pd.isna(row['kernel_name']):
        row_log_directory = log_directory / row['app_name'] / "logs" / "original" / row['scale']
    else:
        row_log_directory = log_directory / row['app_name'] / "logs" / kernel_directory_name(row['kernel_name']) / row['scale'] / f"{app_meta_data['src_model']}-{model}"
        gpu_sqlite_file = row_log_directory / "nsys_report.sqlite"
        gpu_power_csv = row_log_directory / "gpu_power_mem.csv"

    cpu_diagnostic_file = row_log_directory / "time_report.txt"

    print("CPU\n")
    metrics = parse_cpu_metrics(cpu_diagnostic_file)
    print(metrics)

    row["diagnostics"]["peak_cpu_memory_gb"] = metrics["peak_cpu_memory_gb"]
    row["peak_cpu_memory_gb"] = metrics["peak_cpu_memory_gb"]
    row["diagnostics"]["num_cpus_used"] = row["num_threads"]
    # row["diagnostics"]["cpu_memory_bandwidth_gbs"] = np.nan

    if model in ["cuda", "omp_offload"]:
        print("GPU\n")
        metrics = parse_nvidia_metrics(
            sqlite_file=gpu_sqlite_file,
            power_csv=gpu_power_csv,
        )
        print(metrics)

        for key, value in metrics.items():
            row["diagnostics"][key] = value
            row[key] = value

        gpu_compute_fraction = (
            row["diagnostics"]['kernel_time_sec'] /
            (row["diagnostics"]['kernel_time_sec'] + row["diagnostics"]['memcpy_time_sec'])
        )

        row['diagnostics']['gpu_compute_fraction'] = gpu_compute_fraction
        row['gpu_compute_fraction'] = gpu_compute_fraction

    # Resource usage
    hours = row["process_wall_time_sec"] / 3600.0

    if model in ["serial", "omp"]:
        row["diagnostics"]["allocated_cpu_core_hours"] = hours * row["num_cpus_allocated"]

    elif model in ["cuda", "omp_offload"]:
        row["diagnostics"]["allocated_cpu_core_hours"] = hours * row["num_cpus_allocated"]
        row["diagnostics"]["allocated_gpu_hours"] = hours * row["num_gpus_allocated"]

    if model in ["serial", "omp"]:
        row["diagnostics"]["used_cpu_core_hours"] = hours * row["diagnostics"]["num_cpus_used"]

    elif model in ["cuda", "omp_offload"]:
        row["diagnostics"]["used_cpu_core_hours"] = hours * row["diagnostics"]["num_cpus_used"]
        row["diagnostics"]["used_gpu_hours"] = hours * row["diagnostics"]["num_gpus_used"]

    row["allocated_cpu_core_hours"] = row["diagnostics"]["allocated_cpu_core_hours"]
    row["allocated_gpu_hours"] = row["diagnostics"]["allocated_gpu_hours"]
    row["used_cpu_core_hours"] = row["diagnostics"]["used_cpu_core_hours"]
    row["used_gpu_hours"] = row["diagnostics"]["used_gpu_hours"]

    return row

def get_agent_metrics(row, log_directory, agent_meta):
    metrics = {
        "agent_organization": np.nan,
        "llm_organization": np.nan,
        "agent_name": np.nan,
        "llm_model": np.nan,
        "total_cost": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_tokens": 0,
        "total_latency_ms": 0,
        "average_latency_ms": 0,
        "first_log_time": 0,
        "last_log_time": 0,
        "translation_time_sec": 0,
        "num_calls": 0,
    }

    meta_file = row['app_meta']
    with open(meta_file, 'r') as f:
        app_meta_data = yaml.safe_load(f)

    with open(agent_meta, 'r') as f:
        agent_meta_data = yaml.safe_load(f)
    agent_meta_data = agent_meta_data['agent']

    row_log_directory = log_directory / row['app_name'] / "logs" / kernel_directory_name(row['kernel_name'])
    callback_log = row_log_directory / "agent-logs" / f"{app_meta_data['src_model']}-{row['programming_model']}" / "agent_metrics.json"
    first_log_time = None
    last_log_time = None
    metrics['agent_organization'] = agent_meta_data['agent_organization']
    metrics['llm_organization'] = agent_meta_data['llm_organization']
    metrics['agent_name'] = agent_meta_data['agent_name']
    metrics['llm_model'] = agent_meta_data['llm_model']


    with open(callback_log) as f:
        for line in f:
            if not line.strip():
                continue

            metrics["num_calls"] += 1
            log = json.loads(line)

            metrics["total_cost"] += log["cost"]
            metrics["total_prompt_tokens"] += log["prompt_tokens"]
            metrics["total_completion_tokens"] += log["completion_tokens"]
            metrics["total_tokens"] += log["total_tokens"]
            start = datetime.fromisoformat(log["start_time"])
            end = datetime.fromisoformat(log["end_time"])
            metrics["total_latency_ms"] += (end - start).total_seconds() * 1000

            if first_log_time is None or start < first_log_time:
                metrics["first_log_time"] = start
                first_log_time = start

            if last_log_time is None or end > last_log_time:
                metrics["last_log_time"] = end
                last_log_time = start

    metrics["translation_time_sec"] = (last_log_time - first_log_time).total_seconds()
    metrics["average_latency_ms"] = metrics["total_latency_ms"] / metrics["num_calls"]

    for key, value in metrics.items():
        row["agent_metrics"][key] = value
        row[key] = value

    return row

def flatten_dataframe(df: pd.DataFrame, sep: str = ".") -> pd.DataFrame:
    df = df.copy()
    df.drop(columns='params', inplace=True)

    while True:
        # Find columns that still contain dictionaries
        nested_cols = [
            col for col in df.columns
            if df[col].apply(lambda x: isinstance(x, dict)).any()
        ]

        if not nested_cols:
            break

        for col in nested_cols:
            # Expand the dictionary
            expanded = pd.json_normalize(df[col], sep=sep)
            temp_columns = expanded.columns

            # Add the parent prefix
            expanded.columns = [f"{col}{sep}{c}" for c in expanded.columns]

            # Overwrite existing columns if necessary
            for c in expanded.columns:
                df[c] = expanded[c]

            for c in temp_columns:
                if c in df.columns:
                    df.drop(columns=c, inplace=True)

            # Remove the original nested column
            df.drop(columns=col, inplace=True)

    return df

def main():
    args = parse_args()

    df = pd.read_json(args.results, lines=True)

    hardware_config = args.hardware_config
    log_directory = args.log_directory
    agent_meta = args.agent_meta

    # cpu_diagnostic_file = args.cpu_diagnostic_file
    # gpu_diagnostic_files = args.gpu_diagnostic_files
    # gpu_sqlite_file = args.gpu_sqlite_file
    # gpu_power_csv = args.gpu_power_csv

    #df['wall_time_sec'] = df['app_execution_metrics'].apply(lambda x: x.get('wall_time_sec') if isinstance(x, dict) else np.nan)
    #df['FOM'] = df['app_execution_metrics'].apply(lambda x: x.get('FOM') if isinstance(x, dict) else np.nan)
    #print(df.keys())

    print("\n>>>>>>>>>>>> Extracting app metrics <<<<<<<<<<<<\n")
    df = df.apply(extract_app_metrics, axis=1)
    print(df[['app_name', 'FOM', 'time_to_solution_sec']])

    print("\n>>>>>>>>>>> Computing diagnostics <<<<<<<<<<<<\n")
    df = df.apply(compute_resource_metrics, axis=1, log_directory=log_directory)
    print(df[['app_name', 'programming_model', 'peak_cpu_memory_gb', 'peak_gpu_memory_gb', 'used_cpu_core_hours', 'used_gpu_hours']])
    print(df[['app_name', 'programming_model', "num_kernel_launches", "memcpy_time_sec", "kernel_time_sec", "gpu_energy_j", "peak_gpu_power_w", "avg_gpu_power_w"]])

    serial_df = df[df['programming_model'] == 'serial']
    non_serial_df = df[df['programming_model'] != 'serial']
    serial_baselines = serial_df.groupby(['app_name', 'scale'])['time_to_solution_sec'].min().to_dict()
    serial_stdouts = serial_df.set_index(['app_name', 'scale'])['stdout'].to_dict()

    print("\n>>>>>>>>>>> Adding source stdout to all rows <<<<<<<<<<<<\n")
    non_serial_df = non_serial_df.apply(add_source_stdout, axis=1, serial_stdouts=serial_stdouts)
    print("after add source function", non_serial_df.keys())

    print("\n>>>>>>>>>>> Computing agent metrics <<<<<<<<<<<<\n")
    non_serial_df = non_serial_df.apply(get_agent_metrics, axis=1, log_directory=log_directory, agent_meta=agent_meta)
    print(non_serial_df)

    print("\n>>>>>>>>>>> Computing correctness for all rows <<<<<<<<<<<<<\n")
    non_serial_df = non_serial_df.apply(compute_correctness, axis=1)
    #print("Correctness keys: ", non_serial_df.keys())
    print(non_serial_df[['app_name', 'is_correct']])

    print("\n>>>>>>>>>>> Computing benchmark metrics <<<<<<<<<<<<\n")
    non_serial_df = non_serial_df.apply(compute_bench_metrics, axis=1, serial_baselines=serial_baselines)
    combined_df = pd.concat([serial_df, non_serial_df], ignore_index=True)
    print(combined_df[['app_name', 'programming_model', 'FOM', 'time_to_solution_sec', 'speedup', 'efficiency']])

    print("\n>>>>>>>>>>> Getting best runs (fastest wall_time) <<<<<<<<<<<<\n")
    #best_runs_df = final_df.loc[best_indices]
    best_runs_df = combined_df.groupby(['app_name', 'kernel_name', 'programming_model', 'scale'], dropna=False)['time_to_solution_sec'].min()

    print(combined_df['bench_metrics'].apply(lambda x: x.get('speedup') if isinstance(x, dict) else np.nan))
    print()
    print(best_runs_df)

    final_df = flatten_dataframe(combined_df)

    columns_to_remove = [
            "agent_metrics.prompt_tokens",
            "agent_metrics.completion_tokens",
            "agent_metrics.cost",
            "stdout",
            "source_stdout"
        ]

    final_df.drop(columns=columns_to_remove, inplace=True)

    json_string = final_df.to_json(orient='records', indent=4)
    print(json_string)

    Path(args.results.parent / "metrics").mkdir(parents=True, exist_ok=True) 
    final_df.to_json(args.results.parent / "metrics" / "metrics.json", orient='records', indent=4)


if __name__ == "__main__":
    main()
