#!/bin/bash
# The next five tests in ONE job, one training after another:
#   1-3  DANN lambda sweep on flip (lambda 0 and 0.1 exist already): lambda 0.3, 0.5, 1.0
#        for cnn_groupnorm (no BatchNorm -> shows the pure adversarial effect) and cnn_coord (best model)
#   4-5  seed repeats of the best run so far (cnn_coord on preprocessed1, no DANN, seed 0 exists): seeds 1, 2
#
#   cd Photon-Science-Project-2          # repo root, with .venv (see README)
#   sbatch temp/sbatch_train_all.sh
#   squeue -u $USER;  tail -f slurm-sbatch_train_all-<jobid>.out
#
# Run folders (lambda / seed in the name, so the runs can be told apart):
#   runs/<date-time>_cnn_groupnorm_dann_flip_l0.3/, ..._cnn_coord_dann_flip_l1/, ...
#   runs/<date-time>_cnn_coord_preprocessed1_seed1/, ..._seed2/
# Both caches must already exist (build commands in the header of temp/sbatch_train.sh).
#
# Expected runtime on an A100 (100 epochs, measured): cnn_coord + DANN ~52 min, cnn_groupnorm + DANN ~16 min,
# cnn_coord without DANN ~28 min, plus ~3 min data loading per training -> about 4 h 50 min.
# Same job name as the other training jobs: with --dependency=singleton only one of them runs at a time.
#SBATCH --job-name=train_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a10080gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=07:00:00
#SBATCH --dependency=singleton
#SBATCH --output=slurm-sbatch_train_all-%j.out

EPOCHS=100
FLIP=data/cache/bg-off_crop-off_off-off_sqrt0_sb0_blur0_ds1_sc-off_mr0.001_dc-off_fxsim
PRE1=data/cache/bg1_crop-off_off3_sqrt0_sb0.75_blur0_ds1_sc98.5_mr0.05_dc0.3_fxsim
LAMBDAS="0.3 0.5 1"
SWEEP_MODELS="cnn_groupnorm cnn_coord"
SEEDS="1 2"

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1   # print each line immediately (otherwise the .out log fills only in chunks)

echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

for c in "$FLIP" "$PRE1"; do
    [ -r "$c/sim.h5" ] && [ -r "$c/exp.h5" ] || {
        echo "no data in $c: build it first (commands in the header of temp/sbatch_train.sh)"; exit 1; }
done

failed=""

# ---- tests 1-3: DANN lambda sweep on flip
for l in $LAMBDAS; do
    for m in $SWEEP_MODELS; do
        echo; echo "===== $m + DANN lambda_max $l on flip ($EPOCHS epochs), $(date)"
        python src/train.py --cache "$FLIP" --model "$m" --epochs "$EPOCHS" --dann --lambda-max "$l" \
            --name "flip_l$l" || failed="$failed ${m}_l$l"
    done
done

# ---- tests 4-5: seed repeats of cnn_coord on preprocessed1 (no DANN)
for s in $SEEDS; do
    echo; echo "===== cnn_coord on preprocessed1, seed $s ($EPOCHS epochs), $(date)"
    python src/train.py --cache "$PRE1" --model cnn_coord --epochs "$EPOCHS" --seed "$s" \
        --name "preprocessed1_seed$s" || failed="$failed cnn_coord_seed$s"
done

echo; echo "done $(date)"
[ -z "$failed" ] || { echo "FAILED:$failed"; exit 1; }