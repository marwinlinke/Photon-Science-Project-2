#!/bin/bash
# DANN on the best data so far, with the discriminator learning rate following the base OneCycle schedule
# (fix in adversarial.py: before, the discriminator kept a constant lr and won again in the last epochs).
#   cnn_coord + DANN, lambda_max 0.3, preprocessed1, 100 epochs, seed 0
# Compare with: cnn_coord on preprocessed1 without DANN (seeds 0-2, exp MSE 0.0265-0.0272)
# and cnn_coord_dann_flip_l0.3 (constant discriminator lr; disc_acc rose to 0.85 at the end).
# Check in log.csv: disc_lr / lr = 0.5 in every row; disc_acc should no longer climb in the last epochs.
#
#   cd Photon-Science-Project-2          # repo root, with .venv (see README)
#   sbatch temp/sbatch_dannlrupdate.sh
#   squeue -u $USER;  tail -f slurm-sbatch_dannlrupdate-<jobid>.out
#
# Run folder: runs/<date-time>_cnn_coord_dann_dannlrupdate/
# The cache must already exist (build command in the header of temp/sbatch_train.sh).
#
# Expected runtime on an A100: cnn_coord + DANN ~31 s/epoch -> ~52 min + ~3 min data loading.
# Same job name as the other training jobs: with --dependency=singleton only one of them runs at a time.
#SBATCH --job-name=train_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a10080gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --dependency=singleton
#SBATCH --output=slurm-sbatch_dannlrupdate-%j.out

EPOCHS=100
PRE1=data/cache/bg1_crop-off_off3_sqrt0_sb0.75_blur0_ds1_sc98.5_mr0.05_dc0.3_fxsim

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1   # print each line immediately (otherwise the .out log fills only in chunks)

echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

[ -r "$PRE1/sim.h5" ] && [ -r "$PRE1/exp.h5" ] || {
    echo "no data in $PRE1: build it first (commands in the header of temp/sbatch_train.sh)"; exit 1; }

python src/train.py --cache "$PRE1" --model cnn_coord --epochs "$EPOCHS" \
    --dann --lambda-max 0.3 --name dannlrupdate

echo "done $(date)"
