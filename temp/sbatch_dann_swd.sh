#!/bin/bash
# Domain adaptation with a head start for the feature extractor: DANN vs. sliced Wasserstein (SWD).
# Both trainings in ONE job, one after the other, cnn_coord on preprocessed1, 10 + 90 = 100 epochs, seed 0:
#   A  --dann --lambda-max 0.3 --headstart 10              discriminator + gradient reversal (new DANN version)
#   B  --dann --align swd --lambda-max 1 --headstart 10    sliced Wasserstein between sim/exp features, no discriminator
# The first 10 epochs are plain regression (head start), then 90 epochs with the domain term; one OneCycle
# over all 100 epochs, so both are comparable with the earlier 100-epoch runs.
# Compare with: cnn_coord on preprocessed1 without DANN (seeds 0-2, exp R² X 0.21-0.34 over the last 10 epochs)
# and cnn_coord_dann_dannlrupdate (DANN without head start, exp R² X 0.04).
# Check in log.csv:
#   A: disc_acc should stay clearly above 0.5 after epoch 10 and only drop slowly as lambda rises
#   B: domain_loss (= SWD) should go down after epoch 10; disc_acc is empty
#
#   cd Photon-Science-Project-2          # repo root, with .venv (see README)
#   sbatch temp/sbatch_dann_swd.sh
#   squeue -u $USER;  tail -f slurm-sbatch_dann_swd-<jobid>.out
#
# Run folders: runs/<date-time>_cnn_coord_dann_headstart/, runs/<date-time>_cnn_coord_swd_headstart/
# The cache must already exist (build command in the header of temp/sbatch_train.sh).
#
# Expected runtime on an A100: head start ~17 s/epoch, DANN / SWD ~31 s/epoch
# -> ~50 min per training + ~3 min data loading, about 1 h 50 min for both.
# Same job name as the other training jobs: with --dependency=singleton only one of them runs at a time.
#SBATCH --job-name=train_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a10080gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --dependency=singleton
#SBATCH --output=slurm-sbatch_dann_swd-%j.out

HEADSTART=10
EPOCHS=90      # domain-adaptation epochs after the head start (total 100)
MODEL=cnn_coord
PRE1=data/cache/bg1_crop-off_off3_sqrt0_sb0.75_blur0_ds1_sc98.5_mr0.05_dc0.3_fxsim

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1   # print each line immediately (otherwise the .out log fills only in chunks)

echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

[ -r "$PRE1/sim.h5" ] && [ -r "$PRE1/exp.h5" ] || {
    echo "no data in $PRE1: build it first (commands in the header of temp/sbatch_train.sh)"; exit 1; }

failed=""

echo; echo "===== A: $MODEL + DANN, lambda_max 0.3, head start $HEADSTART + $EPOCHS epochs, $(date)"
python src/train.py --cache "$PRE1" --model "$MODEL" --epochs "$EPOCHS" --headstart "$HEADSTART" \
    --dann --lambda-max 0.3 --name headstart || failed="$failed dann"

echo; echo "===== B: $MODEL + SWD, lambda_max 1, head start $HEADSTART + $EPOCHS epochs, $(date)"
python src/train.py --cache "$PRE1" --model "$MODEL" --epochs "$EPOCHS" --headstart "$HEADSTART" \
    --dann --align swd --lambda-max 1 --name headstart || failed="$failed swd"

echo; echo "done $(date)"
[ -z "$failed" ] || { echo "FAILED:$failed"; exit 1; }
