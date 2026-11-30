import math
import torch
import torch.nn.functional as F


def dann_lambda(progress: float, gamma: float = 10.0) -> float:
    return 2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0


def _endless(factory):
    """Restart (and re-shuffle) the iterator whenever it runs out."""
    while True:
        yield from factory()


def train_epoch(model, opt, sched, loss_fn, X, Y, idx, norm, *,
                batches, exp_batches, batch_size, autocast, lambda_max=1.0):
    model.train()
    sim_iter = batches(X, Y, idx, batch_size, shuffle=True)
    exp_iter = _endless(exp_batches)
    total = 0.0
    for (x_sim, y_sim), (x_exp, _) in zip(sim_iter, exp_iter):
        lambd = lambda_max * dann_lambda(sched.last_epoch / sched.total_steps)
        model.domain_classifier.grl.set_lambda(lambd)

        with autocast():
            f_sim = model.feature_extractor(x_sim)
            f_exp = model.feature_extractor(x_exp)
            pred = model.regressor(f_sim).float()
            d_sim = model.domain_classifier(f_sim).float()
            d_exp = model.domain_classifier(f_exp).float()

        task_loss = loss_fn(pred, (y_sim - norm[0]) / norm[1])
        domain_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(d_sim, torch.zeros_like(d_sim))
            + F.binary_cross_entropy_with_logits(d_exp, torch.ones_like(d_exp))
        )

        total_loss = task_loss + domain_loss

        opt.zero_grad()
        total_loss.backward()
        opt.step()
        sched.step()
        total += task_loss.item() * len(x_sim)
    return total / len(idx)