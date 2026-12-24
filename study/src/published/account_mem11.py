"""The parts of an error of the cost model (losses, covariance, other changes), as in the supplement. One function of a longer program that is not needed here."""
import numpy as np


def parts(g, freed, hidden, pred, loss_b, loss_c):
    """error = losses + covariance + other changes, exactly. g: change of each question; freed, hidden: what the rule did to its list; pred: the predicted change;
    loss_b, loss_c: what these questions lose by an outdated note beside the current one and by a hidden needed note, or None if no row by labels was read."""
    g, freed, hidden = np.asarray(g, float), np.asarray(freed, bool), np.asarray(hidden, bool)
    act = freed | hidden
    other, both = float((g * ~act).mean()), float((g * act).mean()) - pred
    if (loss_b is None and freed.any()) or (loss_c is None and hidden.any()):
        return {"losses": None, "covariance": None, "losses and covariance": both, "other changes": other}
    model = (loss_b or 0.0) * float(freed.mean()) - (loss_c or 0.0) * float(hidden.mean())
    return {"losses": model - pred, "covariance": both + pred - model, "losses and covariance": both, "other changes": other}
