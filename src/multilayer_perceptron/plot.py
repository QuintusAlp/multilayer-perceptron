import matplotlib.pyplot as plt

# one colour per model, always in this order (blue, orange, aqua, yellow,
# magenta, green, violet, red): neighbours stay distinct for colour-blind readers
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"  # titles
MUTED = "#666666"  # axes, ticks, legend
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

History = dict[str, list[float]]  # what Model.fit returns: {"loss", "val_loss", "acc", "val_acc"}


def plot_learning_curves(histories: History | dict[str, History], path: str | None = None) -> None:
    """Loss and accuracy per epoch, for one model or several on the same graphs.

    histories: one history (what Model.fit returns),
               or several, each with a name: {"24-24": history_a, "24-24-24": history_b}
    path: where to save the figure as an image (optional); it is then displayed.

    Colour = the model, line style = the dataset (dashed: train, solid: valid).
    """
    if "loss" in histories:  # a single history: give it a name
        histories = {"model": histories}
    if len(histories) > len(COLORS):
        raise ValueError(f"At most {len(COLORS)} models on one graph, got {len(histories)}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        for (name, history), color in zip(histories.items(), COLORS):
            epochs = range(1, len(history[metric]) + 1)  # models may have different epochs
            for key, dataset, style in (
                (metric, "train", "--"),
                (f"val_{metric}", "valid", "-"),
            ):
                values = history[key]
                # the final value goes in the legend, so the numbers are readable too
                ax.plot(
                    epochs,
                    values,
                    color=color,
                    linestyle=style,
                    linewidth=2,
                    label=f"{name} {dataset}  {values[-1]:.4f}",
                )

        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("epoch", color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS)
        ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, labelcolor=MUTED)

    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    plt.show()
