#!/bin/bash
#SBATCH --partition=es1
#SBATCH --account=dummy_account
#SBATCH --qos=es_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --job-name=agent-ecp-bench-codex
#SBATCH --output=$SCRATCH/batch_logs/%x-%j.out
#SBATCH --error=$SCRATCH/batch_logs/%x-%j.err

module purge

# Source the virtual environment
source $SCRATCH/Agent-ECP-Bench/.venv/bin/activate

# Move into the project directory
cd $SCRATCH/Agent-ECP-Bench

# EXPORT API and BASE_URL KEYS HERE

# Run the python script (transtest both translates the tasks and runs test)
python drivers/driver.py \
    --mode transtest \
    --project "$SCRATCH/Agent-ECP-Bench" \
    --workdir "$SCRATCH/workdir" \
    --output "$SCRATCH/results" \
    --hardware configs/hardware_configs/lawrencium.yaml \
    --targets targets/lulesh targets/Quicksilver \
    --agent agents/codex \
    --scales small medium
