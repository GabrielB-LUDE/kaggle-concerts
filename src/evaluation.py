import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
BLUE = "#3b6ea5"


def best_threshold(y, p):
    """Threshold that maximises F1 on out-of-fold probabilities.
    Tests 181 thresholds between 0.05 and 0.95 (step 0.005)."""
    grid = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y, p >= t) for t in grid]
    i = int(np.argmax(scores))
    return grid[i], scores[i]


def cv_oof(make_model, X, y, groups, n_splits=5, seed=SEED):
    """5-fold cross-validation GROUPED BY USER.

    - StratifiedGroupKFold: the 5 rows of a user are always in the same fold
      (otherwise the model would see the user in training and be evaluated on him:
      over-optimistic score). Folds keep about the same purchase rate.
    - make_model: function that returns a NEW untrained model.
    Returns the out-of-fold probabilities (each row predicted by a model that never
    saw it) and the ROC-AUC of each fold."""
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    fold_auc = []
    for train_idx, valid_idx in folds.split(X, y, groups):
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
        fold_auc.append(roc_auc_score(y.iloc[valid_idx], oof[valid_idx]))
    return oof, fold_auc


def summarize(name, y, oof, fold_auc):
    """One line of results: mean / std ROC-AUC over the folds, best threshold and its F1."""
    t, f1 = best_threshold(y, oof)
    return {"model": name, "cv_auc": np.mean(fold_auc), "cv_auc_std": np.std(fold_auc),
            "best_threshold": t, "cv_f1": f1}


def plot_model_comparison(res):
    """Bar charts of the cross-validated F1 and ROC-AUC of every model."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, metric in zip(axes, ["cv_f1", "cv_auc"]):
        ax.barh(res["model"], res[metric], color=BLUE)
        ax.set_xlim(0.5, 1)
        ax.set_title(f"Cross-validated {metric.replace('cv_', '').upper()}")
        ax.invert_yaxis()
        for i, v in enumerate(res[metric]):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_threshold_curve(y, oof):
    """F1 as a function of the decision threshold, with the best one marked."""
    grid = np.linspace(0.1, 0.9, 81)
    t_best, f1_best = best_threshold(y, oof)
    plt.figure(figsize=(6, 3.5))
    plt.plot(grid, [f1_score(y, oof >= t) for t in grid], color=BLUE)
    plt.axvline(t_best, ls="--", c="gray")
    plt.title(f"Out-of-fold F1 vs threshold (best {t_best:.3f} → F1 = {f1_best:.4f})")
    plt.xlabel("Threshold"); plt.ylabel("F1")
    plt.show()
    return t_best, f1_best


def plot_feature_importance(model, columns, top=25):
    """Most important features of a trained LightGBM model.
    'gain' = total improvement of the loss brought by the splits on this feature."""
    importance = pd.Series(model.booster_.feature_importance("gain"), index=columns).sort_values()
    importance.tail(top).plot.barh(figsize=(7, 8), color=BLUE,
                                   title="Feature importance (gain) — final LightGBM")
    plt.tight_layout()
    plt.show()
    return importance
