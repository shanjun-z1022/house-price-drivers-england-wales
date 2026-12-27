"""Shared layout settings for the plotting modules."""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.figure import Figure

# Space (points) between each axes title and its plot, so titles do not touch the
# plot area or a figure-level title above them.
mpl.rcParams["axes.titlepad"] = 12.0

SUPTITLE_GAP = 0.6  # inches reserved at the top of a figure for its main title


def tidy_layout(fig: Figure, tight: bool = True) -> None:
    """
    Lay out ``fig`` with room for its main title (``fig.suptitle``), if any.

    The main title is pinned to the top edge and the axes are placed below a reserved
    band, so the two never overlap, whatever the figure height. With ``tight=False`` the
    layout is only touched when a main title is present.
    """
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is None:
        if tight:
            fig.tight_layout()
        return
    height = fig.get_figheight()
    suptitle.set_y(1 - 0.1 / height)
    suptitle.set_va("top")
    fig.tight_layout(rect=(0, 0, 1, 1 - SUPTITLE_GAP / height))
