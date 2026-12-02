#!/bin/bash
# Z test: how well can Z be predicted alone, and how much would knowing X, Y help?
# Both trainings in ONE job, one after the other, cnn_coord on flip (only flip_y, no blur / background removal), 100 epochs, loss only on Z:
#   B  --targets Z --xy-input zero   Z alone; the head gets zeros where C gets X, Y (control, same network)
#   C  --targets Z --xy-input true   Z with the true X, Y appended to the features (oracle, also at evaluation)
# Compare with A = existing cnn_coord run on flip (all three targets; its R² Z):
#   B > A  -> X/Y and Z compete in the shared network, a separate Z network helps
#   C > B  -> Z depends on X/Y; a 2-stage model (first X, Y, then Z given X, Y) could help
#   C ≈ B  -> X, Y carry no extra information for Z; the problem is the image -> Z mapping itself
#
#   cd Photon-Science-Project-2          # repo root, with .venv (see README)
#   sbatch temp/train_z.sh
#   squeue -u $USER;  tail -f slurm-train_z-<jobid>.out
#
# Run folders: runs/<date-time>_cnn_coord_xyzero_Z_flip/, runs/<date-time>_cnn_coord_xytrue_Z_flip/
# The cache must already exist (build command in the header of temp/sbatch_train.sh).
#
# Expected runtime on an A100: cnn_coord without DANN ~28 min per 100 epochs + ~3 min data loading
# -> about 1 h 05 min for both.
# Same job name as the other training jobs: with --dependency=singleton only one of them runs at a time
# (so this job waits until a running train_all job is finished).
#SBATCH --job-name=train_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a10080gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:45:00
#SBATCH --dependency=singleton
#SBATCH --output=slurm-train_z-%j.out

EPOCHS=100
MODEL=cnn_coord
FLIP=data/cache/bg-off_crop-off_off-off_sqrt0_sb0_blur0_ds1_sc-off_mr0.001_dc-off_fxsim

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1   # print each line immediately (otherwise the .out log fills only in chunks)

echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

[ -r "$FLIP/sim.h5" ] && [ -r "$FLIP/exp.h5" ] || {
    echo "no data in $FLIP: build it first (commands in the header of temp/sbatch_train.sh)"; exit 1; }

failed=""
for xy in zero true; do
    echo; echo "===== $MODEL on flip, --targets Z --xy-input $xy ($EPOCHS epochs), $(date)"
    python src/train.py --cache "$FLIP" --model "$MODEL" --epochs "$EPOCHS" \
        --targets Z --xy-input "$xy" --name flip || failed="$failed xy$xy"
done

echo; echo "done $(date)"
[ -z "$failed" ] || { echo "FAILED:$failed"; exit 1; }
