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
python test_pipeline_vhr.py \
--images_dir /home/eesel/panav.shah/coding_stuff/datasets/vhr/positive_image_set \
--annotations_file /home/eesel/panav.shah/coding_stuff/annotations_entries_vhr.json \
--viz_dir /home/eesel/panav.shah/coding_stuff/ISRO-outputs-vhr/majority_voting_penalty \
--batch_size 1 \
# --num_images 100
end_time=$(date +%s)
elapsed=$(( end_time - start_time ))
echo "Total Time Elapsed: $elapsed seconds"

