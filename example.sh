#!/bin/bash
#SBATCH --job-name=otpt_run
#SBATCH --output=otpt_output.log
#SBATCH --error=otpt_error.log
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH -o panav_logs/%j.out
#SBATCH -e panav_logs/%j.err

# Activate Conda environment
# source /home/eesel/panav.shah/coding_stuff/test
source /home/eesel/panav.shah/miniconda3/etc/profile.d/conda.sh
conda activate isro310
export HF_HOME=/home/eesel/panav.shah/.cache/huggingface
#export TRANSFORMERS_CACHE=/home/eesel/panav.shah/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

start_time=$(date +%s)


python example.py


end_time=$(date +%s)
elapsed=$(( end_time - start_time ))
echo "Total Time Elapsed: $elapsed seconds"

