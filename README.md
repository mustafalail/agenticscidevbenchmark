# Agent-ECP-Bench

## Configuration

Before running the benchmark, **four configuration files** must be prepared:

1. [Hardware Configuration](#1-hardware-configuration)
2. [LiteLLM Configuration](#2-litellm-configuration)
3. [Agent Configuration](#3-agent-configuration)
4. [Target ECP Application Configuration](#4-target-ecp-application-configuration)

---

### 1. Hardware Configuration

The hardware configuration file is located at:

```text
project/configs/hardware_configs/<name-of-your-system>.yaml
```

A **launch configuration** must be defined for each programming model you want to test.

Each launch configuration requires the following:

* **Programming model** — The name of the programming model.
* **Build command** — The command required to build the application for the programming model on the target HPC system.
* **Execute command** — The command used to execute the application. This is typically:

  ```text
  {exec_path} {args}
  ```

  but may include additional commands such as `srun`.
* **Modules and exports** — Any environment modules that must be loaded and environment variables that must be exported.
* **Parameters** — Parameters such as `num_cpus` and `num_threads`.

> **Note:** `num_threads` is the only parameter that changes benchmark behavior. The other parameters are primarily provided for documentation purposes.

Example hardware configurations for the **Lawrencium** and **Perlmutter** supercomputers are provided in:

```text
project/configs/hardware_configs/
```

---

### 2. LiteLLM Configuration

Agent-ECP-Bench uses a **LiteLLM proxy** to record basic agent metrics and provide a unified interface for interacting with LLM providers.

The LiteLLM configuration also allows LLMs from custom providers with different `base_url` values to be used.

> **Note:** Custom providers have currently only been tested with providers that use the OpenAI SDK.

The configuration file is located at:

```text
project/configs/litellm/litellm_proxy.yaml
```

The following must be configured:

* **Model name** — The name used to identify the model.
* **`litellm_params.model`** — A model name that includes the provider's organization root. This is particularly useful for custom providers that use the OpenAI SDK for their LLMs.
* **API base** — The provider's API base URL.
* **API key** — The API key used to authenticate with the provider.

A brief example configuration is provided in:

```text
project/configs/litellm/litellm_proxy.yaml
```

---

### 3. Agent Configuration

Each agent requires an agent configuration file located at:

```text
project/agents/<your-agent>/agent_meta.yaml
```

The following information must be provided:

* **Agent name**

* **Agent organization**

* **LLM model**

* **LLM organization**

  These fields are used as metadata and are stored in the final `metrics.json` file produced by the benchmark.

* **Promptable** — Whether the agent is promptable (`true` or `false`).

* **Command** — The command used to execute the agent.

* **Required variables** *(optional)* — Any variables required for the agent to run.

---

### 4. Target ECP Application Configuration

Each ECP application being benchmarked requires a configuration file. This configuration defines how the application is executed, how its output is parsed, how problem scaling is handled, and which models and kernels should be targeted for translation.

The configuration file is located at:

```text
project/targets/<app_name>/app_meta.yaml
```

The following information must be provided.

#### Application Name

The name of the ECP application.

#### Application Metrics

Define the metrics that should be extracted from the application's output. Typical metrics include:

* Time to solution
* FOM
* `MPI_task`

Each metric must specify a type:

* `key_value`
* `table`

The corresponding key or row/column names must then be provided.

This allows the benchmark to parse the application's output and store the relevant metrics in the benchmark results.

#### Correctness Validation

Correctness can be validated using one of two methods:

* `reference_threshold_diff`
* `string_match`

##### `reference_threshold_diff`

This method checks whether the translated application's output is within a specified numerical tolerance of the original application's output.

The following must be provided:

* **`numerical_tolerance`** — The maximum acceptable numerical difference.
* **Correctness parameters** — The application output strings/fields that produce the values to be compared.

The translated application's output is compared against the original application's output.

##### `string_match`

This method checks whether a specific failure string is present in the application's output.

The following must be provided:

* **Correctness parameter** — The string produced by the application when a failure occurs.

If the specified string is detected, the correctness test fails.

#### Benchmark Configuration

A benchmark configuration must be provided, including:

* **Benchmark** — The command used to execute the application, for example:

  ```text
  ./lulesh2.0
  ```

* **Scales** — The arguments used to define problem sizes.

  The following scales may be provided:

  * `test`
  * `small`
  * `medium`
  * `large`

#### Destination Models

Specify the programming models that the agent should translate the application to.

#### Target Kernels

Specify the kernels that should be translated.

> **Note:** Kernels are not necessarily translated simultaneously. A separate translated version of the application is produced for each kernel listed as a target kernel.

Each target kernel requires:

* **Name**
* **Kernel level**

Kernel levels are defined as follows:

| Level | Description                                                                                      |
| ----- | ------------------------------------------------------------------------------------------------ |
| **1** | Only the function needs to be translated to run in a GPU parallel programming model.             |
| **2** | The function and additional data, such as classes or objects, need to be translated.             |
| **3** | The same requirements as Level 2, and/or multiple dependent kernels or subroutines are involved. |

Example configurations for **LULESH** and **Quicksilver** are provided in:

```text
project/targets/app_name/app_meta.yaml
```

Using an application metadata file, tasks can be generated with a standardized prompt using:

```text
project/utils/generate_tasks.py
```

---

## Running the Benchmark

### 1. Set Up the Environment

Run `setup.sh` to:

1. Clear existing modules.
2. Load Python.
3. Install the dependencies listed in `requirements.txt`.
4. Create and source the Python virtual environment.

From the project root:

```bash
./setup.sh
```

If the virtual environment was not automatically activated, activate it manually:

```bash
source .venv/bin/activate
```

### 2. Configure API Credentials

Export any API keys and/or API base URLs required by the LLM or LLM provider.

For example:

```bash
export API_KEY=<your-api-key>
export API_BASE=<your-api-base-url>
```

The exact environment variables depend on the LLM provider and the LiteLLM configuration.

### 3. Run the Driver

The benchmark driver is located at:

```text
project/drivers/driver.py
```

Multiple targets and scales can be tested in a single run.

The driver supports three modes:

| Mode        | Description                                                                                                                  |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `translate` | Translate the target kernels/tasks and produce the translated applications.                                                  |
| `test`      | Test existing translations in the work directory and write the results to the output directory.                              |
| `transtest` | Translate the target kernels/tasks and test the resulting translations, producing results in the specified output directory. |

### Example

The following example runs the benchmark on **Lawrencium** using the `transtest` mode:

```bash
python drivers/driver.py \
    --mode transtest \
    --project "$SCRATCH/Agent-ECP-Bench" \
    --workdir "$SCRATCH/workdir" \
    --output "$SCRATCH/results" \
    --hardware configs/hardware_configs/lawrencium.yaml \
    --targets targets/lulesh targets/Quicksilver \
    --agent agents/codex \
    --scales small medium
```

---

## Getting Metrics from a Benchmark Run

After completing a translation and test run, use:

```text
project/metrics/analysis.py
```

to generate more detailed metrics and produce a JSON file containing the analysis results.

The results are saved in the specified log/results directory under the `metrics` folder.

### Example

The following command analyzes a benchmark run on Lawrencium:

```bash
python metrics/analysis.py \
    --results "$SCRATCH/Agent-ECP-Bench/example_results/results_codex2/run-outputs/benchmark_run_2026-08-07_01-31-48.jsonl" \
    --hardware-config "$SCRATCH/Agent-ECP-Bench/configs/hardware_configs/lawrencium.yaml" \
    --log-directory "$SCRATCH/Agent-ECP-Bench/example_results/results_codex2/"
```
