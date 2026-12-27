"""Plots for model evaluation and interpretation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting._layout import tidy_layout

# Names shown in figures and tables (the two tuned pipelines are P1 and P2)
DISPLAY_NAMES = {
    "GLM": "P1 (GLM)",
    "GLM splines": "P1 variant (GLM + splines)",
    "LGBM": "P2 (LGBM)",
}


def display_name(name: str) -> str:
    """Label used in figures for a model key such as ``"GLM"``."""
    return DISPLAY_NAMES.get(name, name)


def _finish(fig: plt.Figure, save_path: Path | None) -> None:
    tidy_layout(fig)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_predicted_vs_actual(
    y_true: pd.Series,
    preds: dict[str, np.ndarray],
    n_max: int = 20000,
    save_path: Path | None = None,
    random_state: int = 1209,
) -> None:
    """
    Scatter of predicted vs actual (log axes) for each model, sampled.

    Points on the red 45-degree line are perfect predictions. A cloud tilted flatter
    than the line means the model shrinks towards the mean (under-predicts high prices,
    over-predicts low ones); a wide cloud means large errors. Only a random sample is
    drawn, for speed.
    """
    idx = np.random.default_rng(random_state).choice(
        len(y_true), size=min(n_max, len(y_true)), replace=False
    )
    fig, axes = plt.subplots(1, len(preds), figsize=(6 * len(preds), 5), squeeze=False)
    y = np.asarray(y_true)[idx]
    for ax, (name, pred) in zip(axes[0], preds.items()):
        ax.scatter(y, np.asarray(pred)[idx], s=3, alpha=0.2)
        lims = [y.min(), y.max()]
        ax.plot(lims, lims, color="red", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Actual price per m² (£)")
        ax.set_ylabel("Predicted price per m² (£)")
        ax.set_title(display_name(name))
    _finish(fig, save_path)


def plot_shap_waterfalls(
    decompositions: dict[str, tuple[pd.DataFrame, float, float]],
    title: str,
    save_path: Path | None = None,
    horizontal: bool = False,
) -> None:
    """
    Waterfall plots of one prediction's Shapley decomposition, one panel per model.

    Each bar is a feature (at this sale's value). It starts at the running total,
    beginning at the model's average prediction (the baseline), and moves it up (red) or
    down (blue) until it reaches the model's prediction. Features are in the same order
    in every panel (largest effects first) on a shared axis, so the models can be
    compared. ``decompositions`` maps a model name to (contributions, baseline
    prediction, prediction). With ``horizontal=True`` the panels sit side by side and
    share the feature labels (more compact for reports).
    """
    names = list(decompositions)
    wide = pd.concat(
        {
            name: contrib.set_index("variable")["contribution"]
            for name, (contrib, _, _) in decompositions.items()
        },
        axis=1,
    )
    order = wide.abs().mean(axis=1).sort_values(ascending=False).index
    if horizontal:
        fig, axes = plt.subplots(
            1,
            len(names),
            figsize=(5.2 * len(names) + 2.5, 0.42 * len(order) + 2.2),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        panels = list(axes[0])
    else:
        fig, axes = plt.subplots(
            len(names),
            1,
            figsize=(10, (0.5 * len(order) + 2) * len(names)),
            sharex=True,
            squeeze=False,
        )
        panels = list(axes[:, 0])
    for ax, name in zip(panels, names):
        _, base, pred = decompositions[name]
        total = base
        for i, label in enumerate(order):
            c = wide.loc[label, name]
            colour = "#ff0051" if c > 0 else "#008bfb"
            ax.barh(i, c, left=total, height=0.7, color=colour)
            ax.text(
                max(total, total + c),
                i,
                f" {c:+,.0f}",
                va="center",
                ha="left",
                fontsize=9,
            )
            total += c
        for x in (base, pred):
            ax.axvline(x, color="grey", ls=":", lw=1)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order)
        if not horizontal:
            ax.invert_yaxis()
        ax.set_title(
            f"{display_name(name)}: baseline £{base:,.0f} → prediction £{pred:,.0f}",
            fontsize=11,
        )
    lows, highs = [], []
    for name in names:
        _, base, pred = decompositions[name]
        steps = base + wide[name].reindex(order).cumsum()
        lows.append(min(base, steps.min()))
        highs.append(max(base, steps.max()))
    lo, hi = min(lows), max(highs)
    if horizontal:
        panels[0].invert_yaxis()  # y axis is shared: invert once
    panels[0].set_xlim(lo - 0.05 * (hi - lo), hi + 0.15 * (hi - lo))
    for ax in panels if horizontal else panels[-1:]:
        ax.set_xlabel("Predicted price per m² (£)")
    fig.suptitle(title, fontsize=13)
    _finish(fig, save_path)


def plot_learning_curve(
    evals: dict[str, dict[str, list[float]]],
    n_tuned: int,
    save_path: Path | None = None,
    metric: str = "gamma_deviance",
) -> None:
    """
    LGBM learning curve: training vs validation loss by number of trees.

    The dashed line marks the tuned number of trees. Convergence: the validation curve
    has flattened by then. Overfitting: the training curve keeps falling while the
    validation curve flattens or rises (a growing gap).
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, colour in [("train", "tab:blue"), ("validation", "tab:orange")]:
        loss = evals[name][metric]
        ax.plot(range(1, len(loss) + 1), loss, label=name, color=colour, lw=2)
    ax.axvline(n_tuned, color="grey", ls="--", label=f"tuned n_estimators ({n_tuned})")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Gamma deviance")
    ax.set_title("P2 (LGBM) learning curve")
    ax.legend()
    ax.grid(alpha=0.3)
    _finish(fig, save_path)


def plot_partial_dependence(
    profiles: dict[str, pd.DataFrame],
    variables: list[str],
    save_path: Path | None = None,
    title: str = "Partial dependence",
    ncols: int = 1,
) -> None:
    """
    One panel per variable (stacked, or in ``ncols`` columns), one line per model.

    Used for both PDP and ALE profiles (dalex frames). Numeric variables are drawn
    against their values; categorical ones against their levels, in the order of the
    average prediction. Variables with more than ``MAX_LEVELS`` levels (e.g. local
    authorities) show only the lowest and highest levels, to stay legible.
    """
    nrows = -(-len(variables) // ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(9 if ncols == 1 else 5 * ncols, 3.8 * nrows),
        squeeze=False,
    )
    for ax in axes.flat[len(variables) :]:
        ax.axis("off")
    for ax, var in zip(axes.flat, variables):
        frames = {k: p[p["_vname_"] == var] for k, p in profiles.items()}
        frames = {k: p for k, p in frames.items() if len(p)}
        if not frames:
            ax.set_title(f"{var} (no profile)")
            continue
        x_all = pd.concat([p["_x_"] for p in frames.values()])
        x_num = pd.to_numeric(x_all, errors="coerce")
        numeric = x_num.notna().all() and x_all.nunique() > MAX_LEVELS_CATEGORICAL
        if numeric:
            for name, p in frames.items():
                p = p.assign(_x_=pd.to_numeric(p["_x_"])).sort_values("_x_")
                ax.plot(p["_x_"], p["_yhat_"], label=display_name(name), lw=2)
        else:
            _plot_levels(ax, frames)
        ax.set_title(var, fontweight="bold")
        ax.set_xlabel(var)
        ax.set_ylabel("Mean prediction (£/m²)")
        ax.legend(  # small, semi-transparent box so it hides as little as possible
            title="Model",
            loc="best",
            fontsize=7,
            title_fontsize=7,
            framealpha=0.6,
            borderpad=0.3,
            labelspacing=0.25,
            handlelength=1.2,
            markerscale=0.6,
        )
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=14)
    _finish(fig, save_path)


MAX_LEVELS_CATEGORICAL = 12  # numeric variables with fewer values are drawn by level
MAX_LEVELS_SHOWN = 10  # per end, for variables with very many levels


def _plot_levels(ax: plt.Axes, frames: dict[str, pd.DataFrame]) -> None:
    """Draw lines over the levels of a categorical (or few-valued) variable."""
    wide = pd.concat(
        {k: p.set_index("_x_")["_yhat_"] for k, p in frames.items()}, axis=1
    )
    # Sort numerically if the levels are numbers (e.g. years), else by prediction
    idx_num = pd.to_numeric(pd.Series(wide.index), errors="coerce")
    is_numeric = bool(idx_num.notna().all())
    if is_numeric:
        wide = wide.set_axis(idx_num.to_numpy()).sort_index()
    else:
        wide = wide.loc[wide.mean(axis=1).sort_values().index]
        if len(wide) > 2 * MAX_LEVELS_SHOWN:
            wide = pd.concat([wide.head(MAX_LEVELS_SHOWN), wide.tail(MAX_LEVELS_SHOWN)])
            ax.axvline(MAX_LEVELS_SHOWN - 0.5, color="grey", ls=":", lw=1)
    pos = np.arange(len(wide))
    for name in wide.columns:
        ax.plot(pos, wide[name].to_numpy(), marker="o", label=display_name(name), lw=2)
    ax.set_xticks(pos)
    labels = [f"{v:g}" if is_numeric else str(v) for v in wide.index]
    step = max(1, len(labels) // 20)
    ax.set_xticklabels(
        [lab if i % step == 0 else "" for i, lab in enumerate(labels)],
        rotation=45,
        ha="right",
    )
