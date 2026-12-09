"""Domain adaptation (Task 4) around any base model in src/models/: DANN (--align disc, default) or
sliced Wasserstein alignment (--align swd, see the end of this docstring and train_epoch_swd).

    python src/train.py --cache data/cache/<settings> --model cnn_coord --dann --lambda-max 0.3
    python src/train.py --cache data/cache/<settings> --model cnn_coord --dann --lambda-max 0   # control run
    python src/train.py --cache data/cache/<settings> --model cnn_coord --dann --disc-lr-ratio 1

The base model needs features(x) and head with forward(x) == head(features(x)):
    feature extractor = base.features,   regressor = base.head,
    discriminator     = small MLP on the features behind a gradient reversal layer (built here).

One training step (per simulation batch):
  - the sim batch and an exp_adapt batch go through features() TOGETHER (one concatenated batch), so
    BatchNorm sees one consistent mixed batch, as in the DANN paper (separate passes would normalise
    each domain on its own and overwrite the running statistics alternately);
  - regression loss on the sim part only; domain loss (sim = 0, exp = 1) on both parts;
  - the gradient reversal layer flips the discriminator's gradient into the feature extractor, scaled by
    lambda, which ramps from 0 to lambda_max over training (Ganin & Lempitsky, 2015).
The labels of the experiment are never used. --lambda-max 0 gives the same training loop without the
adversarial effect on the features (control run).

Keeping the discriminator alive (without these it collapsed to chance level after a few epochs:
all ReLU units dead during the learning-rate warm-up, then no gradient to recover):
  1. LeakyReLU instead of ReLU: a unit always passes some gradient, so it cannot die completely;
  2. LayerNorm on the features before the discriminator: stable inputs while the features change scale
     (only inside the discriminator, the regressor sees the features unchanged);
  3. its own optimizer: Adam without weight decay (learning rate see below); the base model keeps
     AdamW + OneCycle from train.py;
  4. gradient clipping (CLIP_NORM) for the base model and the discriminator, each separately.

Learning rate of the discriminator: a fixed multiple of the base model's current learning rate,
disc_lr = --disc-lr-ratio * base_lr (default 0.5), so it follows the OneCycle schedule (warm-up, then
cosine decay to ~0) and the balance between the two stays the same over training. With a constant
learning rate the discriminator won again in the last epochs (disc_acc 0.5 -> 0.85-0.89), because
OneCycle had frozen the feature extractor while the discriminator could still learn: the features
were never aligned, the discriminator was only kept in check. Now both slow down together.

Head start for the feature extractor (--headstart N in train.py, default 0): before the DANN epochs,
N epochs of plain regression on the simulation (train.train_epoch on the base model: no exp batches,
no discriminator, no gradient reversal), as in the first stage of ADDA (Tzeng et al., 2017). The
discriminator then starts on features that already encode X, Y, Z instead of random ones. One OneCycle
schedule runs over all N + --epochs epochs; the lambda ramp (0 -> lambda_max) starts only with the
DANN epochs (start_step in train_epoch).

Sliced Wasserstein alignment (--dann --align swd): no discriminator and no gradient reversal. The
distance between the feature distributions of the sim and the exp half of each mixed batch is measured
directly and minimised together with the regression:  loss = task + lambda * SWD(f_sim, f_exp).
SWD (sliced Wasserstein distance): the features are projected onto SWD_PROJ random unit directions;
in 1D the squared Wasserstein-2 distance is the mean squared difference of the SORTED values, averaged
over the directions. Before that, the features of the whole mixed batch are standardized per dimension
with that batch's own mean / std (with gradient), so the distance is scale-invariant: the network cannot
make it small just by shrinking all features (the regression head could compensate any scale).
Same lambda ramp, head start, clipping and logging as DANN; domain_loss in log.csv is the SWD (unweighted),
disc_acc / disc_grad_norm are empty. Without a discriminator there is no adversarial balance to tune.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DISC_HIDDEN = 128
DISC_LR_RATIO = 0.5  # default of --disc-lr-ratio: discriminator lr = ratio * base lr (at every step)
CLIP_NORM = 5.0     # max. gradient norm per step (base model and discriminator separately)
SWD_PROJ = 128      # --align swd: number of random 1D projections per step


class _GradReverse(torch.autograd.Function):
    """Identity in the forward pass, gradient * (-lambda) in the backward pass."""

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


class GRL(nn.Module):
    def __init__(self):
        super().__init__()
        self.lambd = 0.0   # set every step by train_epoch

    def forward(self, x):
        return _GradReverse.apply(x, self.lambd)


class DANN(nn.Module):
    """Base model + domain discriminator. forward() and features() are the base model's, so
    prediction, evaluation, AdaBN and t-SNE work exactly as without DANN."""

    def __init__(self, base, feat_dim, hidden=DISC_HIDDEN, discriminator=True):
        super().__init__()
        self.base = base
        self.grl = GRL()
        self.discriminator = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, hidden),
                                           nn.LeakyReLU(0.2), nn.Linear(hidden, 1)) if discriminator else None

    def features(self, x):
        return self.base.features(x)

    def forward(self, x):
        return self.base(x)

    def domain_logits(self, f):
        """Features -> logit 'this is an experiment image' (gradient reversed into the features)."""
        return self.discriminator(self.grl(f)).squeeze(1)


@torch.no_grad()
def feature_dim(base, in_shape, device):
    """Size of base.features(x), found with a dummy batch of two images of shape in_shape."""
    was_training = base.training
    base.eval()
    d = base.features(torch.zeros(2, *in_shape, device=device)).shape[1]
    base.train(was_training)
    return d


def set_disc_lr(opt, opt_d, ratio):
    """Set the discriminator's learning rate to ratio * the base model's current one; returns it."""
    lr = ratio * opt.param_groups[0]["lr"]
    for g in opt_d.param_groups:
        g["lr"] = lr
    return lr


def dann_lambda(progress, gamma=10.0):
    """0 -> 1 over training (progress 0 -> 1), the schedule from the DANN paper."""
    return 2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0


def _endless(factory):
    """Restart (and re-shuffle) the iterator whenever it runs out (exp_adapt is much smaller than sim_train)."""
    while True:
        yield from factory()


def train_epoch(model, opt, sched, loss_fn, X, Y, idx, norm, *,
                opt_d, batches, exp_batches, batch_size, autocast, lambda_max, disc_lr_ratio=DISC_LR_RATIO,
                start_step=0):
    """One pass over the simulation training images. opt/sched: base model (AdamW + OneCycle),
    opt_d: discriminator, learning rate = disc_lr_ratio * the base model's. Returns the epoch means
    for log.csv: train_loss_std (regression, standardized units), domain_loss, disc_acc,
    disc_grad_norm (before clipping), the last lambda and the last disc_lr.
    start_step: scheduler step at which the DANN epochs began (after a --headstart); the lambda ramp
    runs from there to the end of training."""
    model.train()
    sums = {"task": 0.0, "domain": 0.0, "acc": 0.0, "gnorm": 0.0}
    n_sim = n_steps = 0
    lambd = 0.0
    d_lr = set_disc_lr(opt, opt_d, disc_lr_ratio)
    for (x_sim, y_sim), (x_exp, _) in zip(batches(X, Y, idx, batch_size, shuffle=True), _endless(exp_batches)):
        lambd = lambda_max * dann_lambda((sched.last_epoch - start_step) / (sched.total_steps - start_step))
        model.grl.lambd = lambd
        n = len(x_sim)

        with autocast():
            f = model.features(torch.cat([x_sim, x_exp]))      # one mixed batch (BatchNorm)
            pred = model.base.head(f[:n]).float()
            d = model.domain_logits(f).float()

        task_loss = loss_fn(pred, (y_sim - norm[0]) / norm[1])
        domain_loss = 0.5 * (F.binary_cross_entropy_with_logits(d[:n], torch.zeros_like(d[:n]))
                             + F.binary_cross_entropy_with_logits(d[n:], torch.ones_like(d[n:])))
        loss = task_loss + domain_loss

        opt.zero_grad()
        opt_d.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.base.parameters(), CLIP_NORM)
        gnorm = nn.utils.clip_grad_norm_(model.discriminator.parameters(), CLIP_NORM)
        opt.step()
        opt_d.step()
        sched.step()                  # base model ...
        d_lr = set_disc_lr(opt, opt_d, disc_lr_ratio)   # ... and the discriminator follows

        with torch.no_grad():   # balanced accuracy: mean of the per-domain accuracies
            acc = 0.5 * ((d[:n] < 0).float().mean() + (d[n:] > 0).float().mean())
        sums["task"] += task_loss.item() * n
        sums["domain"] += domain_loss.item()
        sums["acc"] += acc.item()
        sums["gnorm"] += gnorm.item()
        n_sim += n
        n_steps += 1
    return {"train_loss_std": sums["task"] / n_sim, "domain_loss": sums["domain"] / n_steps,
            "disc_acc": sums["acc"] / n_steps, "disc_grad_norm": sums["gnorm"] / n_steps, "lambda": lambd,
            "disc_lr": d_lr}


def sliced_wasserstein(f_sim, f_exp, n_proj=SWD_PROJ):
    """Squared sliced Wasserstein-2 distance between two feature batches (B, D), computed in float32.
    Both are standardized with the joint batch mean / std first (scale-invariant). Unequal batch sizes
    (last batch of an epoch): the larger one is cut to the smaller one (the batches are shuffled)."""
    f_sim, f_exp = f_sim.float(), f_exp.float()
    n = min(len(f_sim), len(f_exp))
    f_sim, f_exp = f_sim[:n], f_exp[:n]
    f = torch.cat([f_sim, f_exp])
    mean, std = f.mean(0, keepdim=True), f.std(0, keepdim=True) + 1e-5
    f_sim, f_exp = (f_sim - mean) / std, (f_exp - mean) / std
    proj = torch.randn(f.shape[1], n_proj, device=f.device)
    proj = proj / proj.norm(dim=0, keepdim=True)              # random unit directions
    a = (f_sim @ proj).sort(dim=0).values                      # (n, n_proj), sorted per direction
    b = (f_exp @ proj).sort(dim=0).values
    return ((a - b) ** 2).mean()


def train_epoch_swd(model, opt, sched, loss_fn, X, Y, idx, norm, *,
                    batches, exp_batches, batch_size, autocast, lambda_max, start_step=0):
    """Like train_epoch, but the domain term is lambda * SWD between the sim and exp features
    (no discriminator, no gradient reversal). Same return keys as train_epoch (disc_* empty)."""
    model.train()
    sums = {"task": 0.0, "domain": 0.0}
    n_sim = n_steps = 0
    lambd = 0.0
    for (x_sim, y_sim), (x_exp, _) in zip(batches(X, Y, idx, batch_size, shuffle=True), _endless(exp_batches)):
        lambd = lambda_max * dann_lambda((sched.last_epoch - start_step) / (sched.total_steps - start_step))
        n = len(x_sim)

        with autocast():
            f = model.features(torch.cat([x_sim, x_exp]))      # one mixed batch (BatchNorm)
            pred = model.base.head(f[:n]).float()
        task_loss = loss_fn(pred, (y_sim - norm[0]) / norm[1])
        swd = sliced_wasserstein(f[:n], f[n:])
        loss = task_loss + lambd * swd

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.base.parameters(), CLIP_NORM)
        opt.step()
        sched.step()

        sums["task"] += task_loss.item() * n
        sums["domain"] += swd.item()
        n_sim += n
        n_steps += 1
    nan = float("nan")
    return {"train_loss_std": sums["task"] / n_sim, "domain_loss": sums["domain"] / n_steps,
            "disc_acc": nan, "disc_grad_norm": nan, "lambda": lambd, "disc_lr": 0.0}
