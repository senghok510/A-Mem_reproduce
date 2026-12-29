"""Colours and layout shared by the figures of the extension (plots/locomo/extension/ and plots/evermem/)."""

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PLOTS = Path(__file__).resolve().parent
ROOT = PLOTS.parent
TABLES = ROOT / "results/extension/tables"
MODELS = {"llama3.2-1b": "Llama-3.2-1B", "llama3.2-3b": "Llama-3.2-3B", "qwen2.5-1.5b": "Qwen2.5-1.5B"}
# one colour per version, the same in every figure: grey = original A-Mem, blue = with the graph, orange = without it
COLOR = {"original": "#4d4d4d", "original_cut": "#b0b0b0", "graph_spec": "#a9cdf7", "graph_tuned": "#3d8be6",
         "graph_tuned_k20": "#0f4a96", "no_graph": "#eb6834"}
SURFACE, TEXT_1, TEXT_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e8e8e8", "#cccccc"


def read(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(newline="") as f:
        return list(csv.DictReader(f))


def one_decimal(x: float, sign: bool = False) -> str:
    """Rounds halves up: Python shows 8.85 as 8.8, because it stores the number slightly below 8.85."""
    return format(Decimal(str(x)).quantize(Decimal("0.1"), ROUND_HALF_UP), "+" if sign else "")


def style(ax, grid: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)


def bar(ax, x: float, y: float, color: str, width: float) -> None:
    ax.bar(x, y, width, color=color, linewidth=0, zorder=3)
    ax.text(x, y + 0.6, one_decimal(y), ha="center", va="bottom", fontsize=8, color=TEXT_2)


def finish(fig, title: str, note: str, path: Path, versions=()) -> None:
    """versions: (label, colour) pairs for the legend; none for a figure without one."""
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.15 / height, title, fontsize=13, color=TEXT_1, va="top")  # not suptitle: tight_layout adds space for it
    if versions:
        fig.legend(handles=[Patch(facecolor=c, label=label) for label, c in versions], loc="upper left",
                   bbox_to_anchor=(0.006, 1 - 0.42 / height), frameon=False, fontsize=9, labelcolor=TEXT_2, ncols=5)
    fig.text(0.012, 0.1 / height, note, fontsize=8.5, color=TEXT_2, va="bottom")
    top = 0.85 if versions else 0.5
    fig.tight_layout(rect=(0, (0.25 + 0.16 * (note.count("\n") + 1)) / height, 1, 1 - top / height))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {path.relative_to(ROOT)}")
