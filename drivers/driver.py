import os
import subprocess
import yaml
import shutil
import json
import signal
import time
import re
import argparse
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path
from dataclasses import dataclass, field, asdict
import shlex

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run ECP application translation and benchmarking."
    )

    parser.add_argument(
        "--mode",
        choices=["translate", "transtest", "test"],
        required=True,
        help="translate = run the agent then benchmark, "
             "test = benchmark existing translated outputs."
    )

    parser.add_argument(
        "--project",
        type=Path,
        required=True,
        help="Root of the benchmark project."
    )

    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Working directory where translations and test runs are performed (default: <project>/workdir)",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Directory for benchmark outputs (default: <project>/outputs)",
    )

    # parser.add_argument(
    #     "--account",
    #     type=str,
    #     default=None,
    #     help="Account for SLURM/sruns",
    # )

    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="Directory for benchmark outputs",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite translated tasks",
    )

    parser.add_argument(
        "--hardware",
        type=Path,
        required=True,
        help="Hardware configuration YAML."
    )

    parser.add_argument(
        "--targets",
        nargs="+",
        type=Path,
        required=True,
        help="One or more target application directories."
    )

    parser.add_argument(
        "--scales",
        nargs="+",
        default=["test"],
        help="Problem scales to run (e.g. test small large)."
    )

    parser.add_argument(
        "--agent",
        type=Path,
        help="Agent directory (required for translate mode)."
    )

    return parser.parse_args()

@dataclass
class AgentMetrics:
    num_calls: int = 0
    cost: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    translation_time_sec: float = 0.0
    average_latency_ms: float = 0.0

@dataclass
class AppExecutionMetrics:
    time_to_solution_sec: Optional[float] = None
    FOM: Optional[float] = None
    #grind_time_sec: Optional[float] = None
    process_wall_time_sec: Optional[float] = None

@dataclass
class BenchMetrics:
    speedup: Optional[float] = None
    efficiency: Optional[float] = None
    is_correct: Optional[bool] = None

@dataclass
class Diagnostics:
    num_cpus_used: Optional[int] = None
    num_gpus_used: Optional[int] = None
    used_cpu_core_hours: Optional[float] = None
    used_gpu_hours: Optional[float] = None
    allocated_cpu_core_hours: Optional[float] = None
    allocated_gpu_hours: Optional[float] = None
    peak_cpu_memory_gb: Optional[float] = None
    peak_gpu_memory_gb: Optional[float] = None
    gpu_memory_bandwidth_gbs: Optional[float] = None
    memcpy_time_sec: Optional[float] = None
    avg_gpu_power_w: Optional[float] = None
    peak_gpu_power_w: Optional[float] = None
    gpu_energy_j: Optional[float] = None
    kernel_time_sec: Optional[float] = None
    num_kernel_launches: Optional[int] = None

@dataclass
class TaskResult:
    result_desc: str
    scale: str
    params: dict
    programming_model: str
    task_id: str
    kernel_name: str
    kernel_level: int
    did_build: bool = False
    did_run: bool = False
    stdout: str = "No Output"
    num_cpus_allocated: Optional[int] = None
    num_gpus_allocated: Optional[int] = None
    process_wall_time_sec: Optional[float] = None
    app_execution_metrics: AppExecutionMetrics = field(default_factory=AppExecutionMetrics)
    agent_metrics: AgentMetrics = field(default_factory=AgentMetrics)
    bench_metrics: BenchMetrics = field(default_factory=BenchMetrics)
    diagnostics: Diagnostics = field(default_factory=Diagnostics)

    def to_dict(self) -> dict:
        result_dict = asdict(self)

        params_dict = result_dict.get("params", {})
        result_dict["num_threads"] = params_dict.get("num_threads", 1)

        return result_dict

@dataclass
class AppResult:
    result_desc: str
    scale: str
    params: dict
    programming_model: str
    did_build: bool = False
    did_run: bool = False
    stdout: str = "No output"
    num_cpus_allocated: Optional[int] = None
    num_gpus_allocated: Optional[int] = 0
    process_wall_time_sec: Optional[float] = None
    app_execution_metrics: AppExecutionMetrics = field(default_factory=AppExecutionMetrics)
    bench_metrics: BenchMetrics = field(default_factory=BenchMetrics)
    diagnostics: Diagnostics = field(default_factory=Diagnostics)

    def to_dict(self) -> dict:
        result_dict = asdict(self)

        params_dict = result_dict.get("params", {})
        result_dict["num_threads"] = params_dict.get("num_threads", 1)

        return result_dict

@dataclass
class EcpTask:
    task_id: str
    task_file: Path
    output: Path
    log_dir: Path
    workdir: Path
    commands: List[str]
    scales: List[str]
    results: dict
    kernel_name: str
    src_model: Optional[str] = None
    dst_model: Optional[str] = None
    agent_name: Optional[str] = None # TODO: obtain agent and llm name from litellm proxy callback
    llm_name: Optional[str] = None

@dataclass
class EcpApp:
    name: str
    workdir: Path
    tasks_path: Path
    app_dir: Path
    source: Path
    output: Path
    log_dir: Path
    src_model: str
    commands: List[str]
    scales: List[str]
    results: dict
    output_format: dict
    app_meta: Path
    hardware_config: Path
    tasks: Optional[list] = None

    def __post_init__(self):
        tasks_files = [
            f for f in self.tasks_path.glob("**/*.yaml") 
            if f.is_file()
        ]

        self.tasks = []

        for task_file in tasks_files:
            # load in the hardware configurations and task data
            with open(self.hardware_config, 'r') as f:
                config = yaml.safe_load(f)

            with open(task_file, 'r') as f:
                task_data = yaml.safe_load(f)

            with open(self.app_meta, 'r') as f:
                app_meta_data = yaml.safe_load(f)

            task_id = task_data['task_id']
            kernel_name = task_data['kernel_name']

            kernel_meta = app_meta_data['kernels']

            kernel_level = 0 # 0 means not found

            for kernel in kernel_meta:
                if kernel['name'] == kernel_name:
                    kernel_level = kernel['level']

            output = self.output / "translated" / kernel_directory_name(kernel_name) / task_file.stem
            log_dir = self.output / "logs" / kernel_directory_name(kernel_name)
            workdir = self.workdir / "translated" / kernel_directory_name(kernel_name) / task_file.stem

            Path(log_dir).mkdir(parents=True, exist_ok=True)

            # load in programming models that will be used
            src_model = task_data['src_model']
            dst_model = task_data['dst_model']

            # format commands that will be used
            # module_init = config['module_init_path']
            # module_init_cmd = f"source {module_init}"
            launch_configs = config['launch_configs']
            benchmark_exe = app_meta_data['benchmark_config']['benchmark']
            scales_data = app_meta_data['benchmark_config']['scales']

            commands = []
            results = {}

            # TODO: add support for gpu brands for different profiler commands

            for config_key, config_data in launch_configs.items():
                if config_key == dst_model:
                    exec_command = config_data['execute_command']
                    modules_and_exports = config_data['modules_and_exports']

                    for scale in scales_data:
                        if scale in self.scales:
                            arg = scales_data[scale]
                            for param_pair in config_data['params']:
                                Path(log_dir / scale / task_file.stem).mkdir(parents=True, exist_ok=True)

                                if dst_model != "omp":
                                    time_log = log_dir / scale / task_file.stem / "time_report.txt"
                                    profiler_log = log_dir / scale / task_file.stem / "nsys_report"
                                    profiler_wrapper = f"/usr/bin/time -v -o {time_log} nsys profile --stats=true --output={profiler_log} --force-overwrite=true"
                                    # ncu_log = log_dir / scale / "ncu_report"
                                    # ncu_wrapper = f"ncu -o {ncu_log} --force-overwrite"
                                else:
                                    profiler_log = log_dir / "perf_report.txt"
                                    profiler_wrapper = f"/usr/bin/time -v -o {time_log} perf stat -o {profiler_log} -e cycles,instructions"


                                format_params = {}
                                format_args = {
                                    "exec_path": benchmark_exe,
                                    "args": arg,
                                }

                                format_args.update(param_pair)
                                format_params.update(param_pair)

                                try:
                                    modules_and_exports = modules_and_exports.format(**format_params)
                                    command = exec_command.format(**format_args)
                                    full_command = f"{modules_and_exports} && {profiler_wrapper} {command}"
                                    # ncu_command = f"{modules_and_exports} && dcgmi profile --pause && {ncu_wrapper} {command} && dcgmi profile --resume"
                                except KeyError as e:
                                    raise KeyError(
                                        f"Missing expected format key {e} for model '{config_key}'. "
                                        f"Check that your YAML params list contains this key."
                                    )

                                commands.append(full_command)
                                # commands.append(ncu_command)

                                result_desc = f"\n{self.name}: Task result for translated kernel, {kernel_name} (level: {kernel_level}), executed with:\n    - destination model: {dst_model}\n    - scale: {scale}\n    - argument: {arg}\n    - parameter: ({param_pair})"
                                print(result_desc)
                                results[full_command] = TaskResult(result_desc, scale, param_pair, dst_model, task_id, kernel_name, kernel_level)


            task = EcpTask(
                task_id=task_id,
                task_file=task_file,
                output=output,
                log_dir=log_dir,
                workdir=workdir,
                commands=commands,
                scales=self.scales,
                results=results,
                kernel_name=kernel_name,
                src_model=src_model,
                dst_model=dst_model
            )

            self.tasks.append(task)

class EcpWorkspace:
    def __init__(
        self,
        project: Path,
        workdir: Path,
        output: Path,
        target_apps: List[Path],
        hardware_config: Path,
        scales: List[str],
        benchmark_mode: str
    ) -> None:
        self.project = project
        self.workdir = workdir
        self.output = output
        self.target_apps = target_apps
        self.hardware_config = hardware_config
        self.scales = scales
        self.benchmark_mode = benchmark_mode

        self.apps: List[EcpApp] = []

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.results_jsonl = output / "run-outputs" / f"benchmark_run_{timestamp}.jsonl"
        Path(output / "run-outputs").mkdir(parents=True, exist_ok=True)

        for app_path in self.target_apps:
            if app_path.exists():
                workdir_app_path = self.workdir / app_path.name
                output_app_path = self.output / app_path.name
                log_dir = output_app_path / "logs" / "original"

                shutil.copytree(app_path, workdir_app_path / "original" , dirs_exist_ok=True)
                Path(log_dir).mkdir(parents=True, exist_ok=True)

                app_meta_path = app_path / "app_meta.yaml"

                # load in the output formats of the ECP application
                with open(app_meta_path, 'r') as f:
                    app_meta_data = yaml.safe_load(f)

                output_format = app_meta_data['outputs']
                src_model = app_meta_data['src_model']

                # load in tasks path
                if self.benchmark_mode == "test":
                    tasks_path = workdir_app_path / "translated"
                else:
                    tasks_path = app_path / "kernels"

                print(tasks_path)

                # format commands that will be used
                with open(self.hardware_config, 'r') as f:
                    config = yaml.safe_load(f)

                # module_init = config['module_init_path']
                # module_init_cmd = f"source {module_init}"
                launch_configs = config['launch_configs']
                benchmark_exe = app_meta_data['benchmark_config']['benchmark']
                scales_data = app_meta_data['benchmark_config']['scales']

                commands = []
                results = {}

                for config_key, config_data in launch_configs.items():
                    if config_key == src_model:
                        exec_command = config_data['execute_command']
                        modules_and_exports = config_data['modules_and_exports']

                        for scale in scales_data:
                            if scale in self.scales:
                                arg = scales_data[scale]
                                for param_pair in config_data['params']:
                                    Path(log_dir / scale).mkdir(parents=True, exist_ok=True)

                                    profiler_log = log_dir / scale / "perf_report.txt"
                                    time_log = log_dir / scale / "time_report.txt"
                                    profiler_wrapper = f"/usr/bin/time -v -o {time_log} perf stat -o {profiler_log} -e cycles,instructions"

                                    format_params = {}
                                    format_args = {
                                        "exec_path": benchmark_exe,
                                        "args": arg,
                                    }

                                    format_args.update(param_pair)
                                    format_params.update(param_pair)

                                    try:
                                        modules_and_exports = modules_and_exports.format(**format_params)
                                        command = exec_command.format(**format_args)
                                        full_command = f"{modules_and_exports} && {profiler_wrapper} {command}"
                                    except KeyError as e:
                                        raise KeyError(
                                            f"Missing expected format key {e} for model '{config_key}'. "
                                            f"Check that your YAML params list contains this key."
                                        )

                                    commands.append(full_command)

                                    result_desc = f"\n{app_path.name}: App result for original source code executed with:\n    - scale: {scale}\n    - argument: {arg}\n    - parameter: ({param_pair})"
                                    print(result_desc)
                                    results[full_command] = AppResult(result_desc, scale, param_pair, src_model)

                # create the ecp applications with the loaded information above
                app = EcpApp(
                    name=app_path.name,
                    workdir=workdir_app_path,
                    tasks_path=tasks_path,
                    app_dir=app_path,
                    source=app_path / "src",
                    output=output_app_path,
                    log_dir=log_dir,
                    src_model=src_model,
                    commands=commands,
                    scales=self.scales,
                    results=results,
                    output_format=output_format,
                    app_meta=app_meta_path,
                    hardware_config=self.hardware_config
                )

                self.apps.append(app)

    def __repr__(self):
        return f"\nCreated workspace with temporary files location \"{self.workdir}\" and output location \"{self.output}\"."

    def print_apps(self):
        for app in self.apps:
            print("==================================")
            print(f"App Name: {app.name}")
            # print(f"Commands: {app.commands}")
            print(f"workdir: {app.workdir}")
            print(f"Output: {app.output}\n")

# inputs: agent directory, task/kernel directory, kernel name, harware-config path
# outputs/results: agent runs the task
def run_agent(agent_dir: str, workspace: EcpWorkspace, keep_source: bool, overwrite: bool):
    print(repr(workspace))
    print()
    workspace.print_apps()

    # load in the yaml and configs
    agent_yaml = os.path.join(agent_dir, "agent_meta.yaml")
    with open(agent_yaml, 'r') as f:
        config = yaml.safe_load(f)

    agent_info = config['agent']

    for app in workspace.apps:
        if overwrite:
            if os.path.exists(app.workdir / "translated"):
                shutil.rmtree(app.workdir / "translated")

        for task in app.tasks:
            if not os.path.exists(task.workdir):
                if os.path.exists(task.output):
                    shutil.rmtree(task.output)

                task_agent_log_dir = task.log_dir / "agent-logs" / task.task_file.stem
                if os.path.exists(task_agent_log_dir):
                    shutil.rmtree(task_agent_log_dir)

                shutil.copytree(app.source, task.workdir / "src", dirs_exist_ok=True)
                workdir_task_file = task.workdir / task.task_file.name
                workdir_task_file.touch(exist_ok=True)

                with open(task.task_file, 'r') as f:
                    task_data = yaml.safe_load(f)

                with open(workdir_task_file, 'w') as f:
                    yaml.safe_dump(task_data, f, indent=4)

                task_string = "\n".join(f"{key.replace('_', ' ').title()}: {value}" for key, value in task_data.items())
                print(task_string)

                task_workdir_src = task.workdir / "src"
                build_dir = task_workdir_src / "build"

                # TODO: Potentially add something that automatically deletes the executable
                if build_dir.is_dir():
                    shutil.rmtree(build_dir)

                # Start proxy

                proxy_port = "4001"

                task_agent_log_dir.mkdir(parents=True, exist_ok=True)

                proxy_log_path =  task_agent_log_dir / "litellm_proxy_output.log"
                callback_log = task_agent_log_dir / "agent_metrics.json"

                callback_log.touch(exist_ok=True)

                proxy_env = os.environ.copy()
                proxy_env["JSON_LOGS"] = "True"
                proxy_env["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")
                proxy_env["OPENAI_BASE_URL"] = os.getenv("OPENAI_API_BASE", "")
                proxy_env["OPENAI_API_BASE"] = os.getenv("OPENAI_API_BASE", "")
                proxy_env["LITELLM_LOG"] = "DEBUG"
                proxy_env["AGENT_LOG"] = str(task_agent_log_dir)
                proxy_env["AGENT_DIR"] = agent_dir
                proxy_env["TASK_FILE"] = str(task.task_file)

                proxy_env["PYTHONPATH"] = (
                    str(workspace.project)
                    + os.pathsep
                    + proxy_env.get("PYTHONPATH", "")
                )

                print(f"Booting LiteLLM tracking proxy for {task.task_id}...")

                with open(proxy_log_path, "w") as log_file:
                    proxy_process = subprocess.Popen(
                        [
                            "litellm",
                            "--config", "configs/litellm/litellm_proxy.yaml",
                            "--port", proxy_port,
                        ],
                        stdout=log_file,
                        stderr=log_file,
                        cwd=workspace.project,
                        env=proxy_env,
                        preexec_fn=os.setsid,
                    )

                time.sleep(3)

                if proxy_process.poll() is not None:
                    raise RuntimeError(
                        f"LiteLLM proxy exited with code {proxy_process.returncode}"
                    )

                agent_env = os.environ.copy()
                agent_env["OPENAI_API_BASE"] = "http://127.0.0.1:4001/v1"
                agent_env["OPENAI_BASE_URL"] = "http://127.0.0.1:4001/v1"
                agent_env["OPENAI_API_KEY"] = "sk-dummy-key-placeholder-value-12345"
                agent_env["PROXY_API_BASE"] = "http://127.0.0.1:4001/v1"
                agent_env["PROXY_BASE_URL"] = "http://127.0.0.1:4001/v1"
                agent_env["PROXY_API_KEY"] = "sk-dummy-key-placeholder-value-12345"
                agent_env["MSWEA_COST_TRACKING"] = "ignore_errors"
                agent_env["LITELLM_LOGGING_TAGS"] = f"App: {app.name}, Task: {task.task_id}"

                yaml_command = agent_info['execute_command']
                split_command = shlex.split(yaml_command)

                replacements = {
                    "{workdir_dir}": str(app.workdir),
                    "{task}": task_string,
                    "{provider}": "http://127.0.0.1:4001/v1",
                }

                final_command = [replacements.get(arg, arg) for arg in split_command]

                print(f"Executing Agent [{agent_info['name']}] with command: {final_command}")
                agent_src = os.path.join(agent_dir, "agent")

                try:
                    subprocess.run(
                        final_command,
                        shell=False,
                        cwd=task.workdir,
                        capture_output=False,
                        env=agent_env
                    )

                finally:
                    proxy_process.terminate()
                    proxy_process.wait()

                try:
                    if keep_source:
                        task.source = task.output / "src"
                        shutil.copytree(task.workdir / "src" , task.source, dirs_exist_ok=True)

                        # Remove .git directory
                        git_dir = os.path.join(task.source, ".git")
                        if os.path.exists(git_dir):
                            shutil.rmtree(git_dir)

                except (OSError, shutil.Error) as e:
                    print("Error saving output: %s", e)
                    raise

            else:
                print(f"\nTask {task.task_file} already has a translation.")

    return None

def build_app(app: EcpApp, workspace: EcpWorkspace):
    app_workdir_src = app.workdir / "original" / "src"
    build_dir = app_workdir_src / "build"

    # TODO: Potentially add something that automatically deletes the executable
    if build_dir.is_dir():
        shutil.rmtree(build_dir)

    if not build_dir.is_dir():
        build_dir = app_workdir_src

    with open(workspace.hardware_config, 'r') as f:
        build_data = yaml.safe_load(f)

    build_command = build_data['launch_configs'][app.src_model]['build_command']
    # module_init = build_data['module_init_path']
    final_command = f"{build_command}"
    print(final_command)

    build_result = subprocess.run(
                    final_command,
                    shell=True,
                    cwd=build_dir,
                    capture_output=True,
                    text=True,
                    env=os.environ
                )

    did_build = (build_result.returncode == 0)
    print("STDOUT: ", build_result.stdout)
    print("STDERR: ", build_result.stderr)

    for command in app.commands:
        result = app.results[command]
        result.did_build = did_build
        print(f"\n-----------------\nApp build result: {did_build}\n    result object: {app.results[command]}")

    if did_build:
        for task in app.tasks:
            for command in task.commands:
                if command in task.results:
                    build_dir = task.workdir / "src" / "build"

                    if build_dir.is_dir():
                        shutil.rmtree(build_dir)

                    if not build_dir.is_dir():
                        build_dir = task.workdir / "src"


                    with open(workspace.hardware_config, 'r') as f:
                        build_data = yaml.safe_load(f)

                    build_command = build_data['launch_configs'][task.dst_model]['build_command']
                    # module_init = build_data['module_init_path']
                    final_command = f"{build_command}"
                    print(final_command)

                    build_result = subprocess.run(
                                    final_command,
                                    shell=True,
                                    cwd=build_dir,
                                    capture_output=True,
                                    text=True,
                                    env=os.environ
                                )

                    did_build = (build_result.returncode == 0)
                    print("STDOUT: ", build_result.stdout)
                    print("STDERR: ", build_result.stderr)

                    result = task.results[command]
                    result.did_build = did_build
                    print(f"\n-----------------\nTask {task.task_id} build result: {did_build}\n    result object: {task.results[command]}")

    return did_build

# TODO: add support for different problem scales
def run_app(app: EcpApp, workspace: EcpWorkspace):
    smi_cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,power.draw,memory.used,utilization.gpu",
        "--format=csv",
        f"-lms", "100"
    ]

    for command in app.commands:
        build_dir = app.workdir / "original" / "src" / "build"

        if build_dir.is_dir():
            run_dir = build_dir
        else:
            run_dir = app.workdir / "original" / "src"

        print("\n-----------------------------------------------\n")
        print(f"Running {app.name} with {command}\nin {run_dir}\n")
        print("''''''''''''''''''''''''''''''''''")

        run_src_model = subprocess.run(
                command,
                shell=True,
                cwd=run_dir,
                capture_output=True,
                text=True,
                env=os.environ
            )

        did_run = (run_src_model.returncode == 0)
        print("STDOUT: ", run_src_model.stdout)
        print("STDERR: ", run_src_model.stderr)

        result = app.results[command]
        result.stdout = run_src_model.stdout
        result.did_run = did_run

        cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
        ntasks = int(os.environ.get("SLURM_NTASKS", 1))

        if cpus_per_task is not None:
            num_cpus_allocated = int(cpus_per_task) * ntasks
        else:
            num_cpus_allocated = np.nan

        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")

        if cuda_visible:
            num_gpus_allocated = len(
                [x for x in cuda_visible.split(",") if x.strip()]
            )
        else:
            num_gpus_allocated = 0

        result.num_cpus_allocated = num_cpus_allocated
        result.num_gpus_allocated = num_gpus_allocated

        if did_run:
            result.bench_metrics.is_correct = True

        # extract_app_metrics(app, result)
        output_result(app, workspace, result)

        print("''''''''''''''''''''''''''''''''''\n")
        print(f"\nApp run result: {did_run}\n    result object: {app.results[command]}\n--------------------------------------\n")

    if run_src_model.returncode == 0:
        for task in app.tasks:
            for command in task.commands:
                # if command in task.results:
                power_csv_path = task.log_dir / task.results[command].scale / task.task_file.stem / "gpu_power_mem.csv"
                with open(power_csv_path, "w") as power_file:
                    profiler_start = time.perf_counter()

                    smi_process = subprocess.Popen(
                        smi_cmd, 
                        stdout=power_file, 
                        stderr=subprocess.PIPE, 
                        text=True
                    )

                    time.sleep(0.1)

                    profiler_ready = time.perf_counter()

                    try:
                        build_dir = task.workdir / "src" / "build"

                        if build_dir.is_dir():
                            run_dir = build_dir
                        else:
                            run_dir = task.workdir / "src"

                        print("\n-----------------------------------------------\n")
                        print(f"Running {app.name} with {command}\nin {run_dir}\n")
                        print("''''''''''''''''''''''''''''''''''")

                        process_start = time.perf_counter()

                        run_result = subprocess.run(
                                command,
                                shell=True,
                                cwd=run_dir,
                                capture_output=True,
                                text=True,
                                env=os.environ
                            )

                        process_end = time.perf_counter()

                        time.sleep(0.15)

                    finally:
                        smi_process.send_signal(signal.SIGINT)

                        try:
                            smi_process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            smi_process.kill()

                        power_file.flush()
                        os.fsync(power_file.fileno())

                        profiler_end = time.perf_counter()

                did_run = (run_result.returncode == 0)
                print("STDOUT: ", run_result.stdout)
                print("STDERR: ", run_result.stderr)

                result = task.results[command]
                result.stdout = run_result.stdout
                result.did_run = did_run

                if cpus_per_task is not None:
                    num_cpus_allocated = int(cpus_per_task) * ntasks
                else:
                    num_cpus_allocated = np.nan

                cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")

                if cuda_visible:
                    num_gpus_allocated = len(
                        [x for x in cuda_visible.split(",") if x.strip()]
                    )
                else:
                    num_gpus_allocated = 0

                result.num_cpus_allocated = num_cpus_allocated
                result.num_gpus_allocated = num_gpus_allocated

                # extract_app_metrics(app, result)
                output_result(app, workspace, result)

                print("''''''''''''''''''''''''''''''''''\n")
                print(f"\nTask {task.task_id} run result: {did_run}\n    result object: {task.results[command]}\n--------------------------------------\n")

                result.process_wall_time_sec = process_end - process_start
                profiler_startup_sec = profiler_ready - profiler_start
                profiler_shutdown_sec = profiler_end - process_end
                profiler_total_time_sec = profiler_end - profiler_start

                if did_run:
                    output_result(app, workspace, result)

                print(f"Process runtime: {result.process_wall_time_sec:.3f} s")
                print(f"Profiler startup: {profiler_startup_sec:.3f} s")
                print(f"Profiler shutdown: {profiler_shutdown_sec:.3f} s")
                print(f"Profiler total time: {profiler_total_time_sec:.3f} s")

    return did_run

def kernel_directory_name(kernel_name: str) -> str:
    """Convert a C++ qualified function name into a filesystem-safe directory name."""
    return kernel_name.replace("::", "_")

def output_result(app: EcpApp, workspace: EcpWorkspace, result: AppResult | TaskResult):
    result_dict = result.to_dict()
    result_dict["app_name"] = app.name
    result_dict["app_meta"] = str(app.app_meta) if hasattr(app, "app_meta") else None
    #{
        #"harware_config": str(app.hardware_config)
        #"app_dir": str(app.app_dir),
        #"app_output_dir": str(app.output),
        # "golden_reference_file": str(app.workdir / f"{app.name}_golden.json") 
    #}

    # del result_dict['stdout'] # TODO: change to pop if you want to put it in a separate log file

    if type(result) == TaskResult:
        result_dict["kernel_name"] = result.kernel_name
    else:
        result_dict["kernel_name"] = None

    with open(workspace.results_jsonl, 'a') as f:
        f.write(json.dumps(result_dict) + "\n")

    return None

def test_app(app: EcpApp, workspace: EcpWorkspace):
    build_result = build_app(app, workspace)

    run_result = run_app(app, workspace)

def test_all_apps(workspace: EcpWorkspace):
    # run the apps command execute command in the hardware config
    for app in workspace.apps:
        if app.workdir.is_dir():
            print("\nOutput directory found.")
            print(f"\n>>>>>>>> Building and running app: {app.name} <<<<<<<<<")
        else:
            print("No output found. You must run a translation first.")
            break

        test_app(app, workspace)

    # if os.path.exists(workspace.workdir):
    #    shutil.rmtree(workspace.workdir)

def main():
    args = parse_args()

    if args.mode == "translate" and args.agent is None:
        raise ValueError("--agent is required when using --mode translate")

    project = args.project

    workspace = EcpWorkspace(
        project=project,
        workdir=args.workdir or (project / "workdir"),
        output=args.output or (project / "output"),
        target_apps=args.targets,
        hardware_config=args.hardware,
        scales=args.scales,
        benchmark_mode=args.mode,
    )

    keep_source = args.keep_source
    overwrite = args.overwrite

    if args.mode == "translate":
        run_agent(args.agent, workspace, keep_source, overwrite)

    elif args.mode == "transtest":
        run_agent(args.agent, workspace, keep_source, overwrite)
        test_all_apps(workspace)

    elif args.mode == "test":
        test_all_apps(workspace)

if __name__ == "__main__":
    main()
