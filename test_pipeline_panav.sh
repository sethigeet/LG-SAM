#!/bin/bash
#SBATCH --job-name=otpt_run
#SBATCH --output=otpt_output.log
#SBATCH --error=otpt_error.log
#SBATCH --partition=dgx
#SBATCH --qos=dgx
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
python test_pipeline_panav.py \
--images_dir /home/eesel/panav.shah/coding_stuff/datasets/VRSBench_Data/Images_val \
--annotations_file /home/eesel/panav.shah/coding_stuff/annotations_entries.json \
--viz_dir /home/eesel/panav.shah/coding_stuff/ISRO-outputs/QwenRemoteSAMSAM3_2 \
--batch_size 1 \
# --num_images 10
end_time=$(date +%s)
elapsed=$(( end_time - start_time ))
echo "Total Time Elapsed: $elapsed seconds"

