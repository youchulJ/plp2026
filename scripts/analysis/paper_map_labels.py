"""Readable target markers and external labels on satellite RGB maps."""
import numpy as np
from matplotlib import patheffects as pe


def draw_target(ax, polygon, target, passed, pass_color, fail_color, fontsize=11, label_offset=None):
    effects = [pe.Stroke(linewidth=4.0, foreground="#202020"),
               pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]
    if passed:
        line, = ax.plot(polygon[:, 0], polygon[:, 1], color=pass_color,
                        linewidth=1.7, zorder=15)
        line.set_path_effects(effects)
    else:
        for first, last in ((0, 2), (1, 3)):
            line, = ax.plot(polygon[[first, last], 0], polygon[[first, last], 1],
                            color=fail_color, linewidth=1.7, zorder=15)
            line.set_path_effects(effects)
    center = np.mean(polygon[:-1], axis=0)
    offsets = {"T1": (25, -22), "T2": (-28, 0), "T3": (25, 22)}
    offset = label_offset if label_offset is not None else offsets[target]
    # Separate the leader from the text box: automatic annotation clipping
    # otherwise gives horizontal and diagonal leaders different lengths.
    direction = np.asarray(offset, dtype=float)
    direction /= np.linalg.norm(direction)
    leader = ax.annotate("", center, xytext=direction * 28, textcoords="offset points",
                         arrowprops={"arrowstyle": "-", "color": "#222222",
                                     "linewidth": 0.8, "shrinkA": 0, "shrinkB": 4},
                         zorder=20)
    leader.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])
    label = ax.annotate(target, center, xytext=direction * np.hypot(25, 22), textcoords="offset points",
                        color="#171717", fontsize=fontsize, fontweight="bold",
                        ha="left" if offset[0] > 0 else "right", va="center",
                        zorder=20)
    label.set_path_effects([pe.Stroke(linewidth=3, foreground="white"), pe.Normal()])
