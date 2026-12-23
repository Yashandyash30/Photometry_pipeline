"""Matplotlib backend management and interactive semi-auto GUI widgets.

Strictly free of CLI-only imports (typer/rich/questionary) and free of
photutils/Stage-5-only imports so both `pyraf` (Stage 1) and `astro_photometry`
(Stage 5) can import this module cleanly.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from photpipe.config import update_run_config_fields

_INTERACTIVE_NB_TOKENS = ("ipympl", "widget", "nbagg", "qt", "tk", "macosx", "gtk")


def _in_jupyter_notebook() -> bool:
    try:
        from IPython import get_ipython

        ipy = get_ipython()
        return ipy is not None and ipy.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def _has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def configure_matplotlib_backend(mode: str = "semi-auto", prefer_gui: bool = True) -> dict[str, Any]:
    """Configure Matplotlib backend before importing pyplot.

    Returns {'backend': str, 'is_interactive': bool, 'in_jupyter': bool}.
    """
    import matplotlib

    in_jup = _in_jupyter_notebook()
    if in_jup:
        cur = str(matplotlib.get_backend())
        low = cur.lower()
        is_inter = any(tok in low for tok in _INTERACTIVE_NB_TOKENS) and ("inline" not in low)
        return {"backend": cur, "is_interactive": is_inter, "in_jupyter": True}

    norm_mode = str(mode or "auto").strip().lower()
    if norm_mode == "auto" or not prefer_gui or not _has_display():
        matplotlib.use("Agg", force=True)
        return {"backend": "Agg", "is_interactive": False, "in_jupyter": False}

    for candidate in ("QtAgg", "TkAgg"):
        try:
            matplotlib.use(candidate, force=True)
            import matplotlib.pyplot as _plt  # noqa: F401
            return {"backend": candidate, "is_interactive": True, "in_jupyter": False}
        except Exception:
            continue

    matplotlib.use("Agg", force=True)
    return {"backend": "Agg", "is_interactive": False, "in_jupyter": False}


def _zscale_limits(data: np.ndarray) -> tuple[float, float]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 0.0, 1.0
    p2, p98 = np.percentile(finite, [2.0, 98.0])
    if p98 <= p2:
        p2, p98 = float(np.min(finite)), float(np.max(finite)) + 1e-6
    return float(p2), float(p98)


def _save_figure_without_widgets(
    fig: Any,
    widget_axes: list[Any],
    path: str | Path,
    dpi: int = 140,
) -> Path:
    """Save a Matplotlib figure without any interactive widget axes or footer whitespace."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not widget_axes:
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out

    prev_vis = [ax.get_visible() for ax in widget_axes]
    prev_bottom = float(fig.subplotpars.bottom)
    try:
        for ax in widget_axes:
            ax.set_visible(False)
        fig.subplots_adjust(bottom=0.08)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    finally:
        fig.subplots_adjust(bottom=prev_bottom)
        for ax, vis in zip(widget_axes, prev_vis):
            ax.set_visible(vis)
    return out


# =====================================================================
# 1. Stage 1 — Interactive Dust-Donut Picker
# =====================================================================

class DonutPickerController:
    """Interactive click-and-drag circle picker for dust donuts on NormMasterFlat."""

    def __init__(
        self,
        norm_flat: np.ndarray,
        existing_circles: list[list[float]] | None = None,
        show_widgets: bool = True,
    ):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.norm_flat = np.asarray(norm_flat, dtype=float)
        self._initial = [[float(c[0]), float(c[1]), float(c[2])] for c in (existing_circles or [])]
        self.circles: list[list[float]] = [list(c) for c in self._initial]
        self._drag_origin: tuple[float, float] | None = None
        self._preview_patch = None
        self._circle_patches: list[Any] = []
        self.accepted = False
        self._widget_axes: list[Any] = []

        self.fig, self.ax = plt.subplots(figsize=(9, 8))
        vmin, vmax = _zscale_limits(self.norm_flat)
        self.ax.imshow(self.norm_flat, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        self.ax.set_title("Dust-Donut Picker: Left-drag=Add | Right-click=Remove | Accept to Save")
        self.ax.set_xlabel("X (pixels)")
        self.ax.set_ylabel("Y (pixels)")

        if show_widgets:
            self.fig.subplots_adjust(bottom=0.14)
            ax_reset = self.fig.add_axes([0.28, 0.03, 0.16, 0.055])
            ax_accept = self.fig.add_axes([0.56, 0.03, 0.16, 0.055])
            self._widget_axes = [ax_reset, ax_accept]
            self.btn_reset = Button(ax_reset, "Reset")
            self.btn_accept = Button(ax_accept, "Accept")
            self.btn_reset.on_clicked(self._on_reset)
            self.btn_accept.on_clicked(self._on_accept)
        else:
            self.btn_reset = None
            self.btn_accept = None

        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self._redraw()

    def add_circle(self, cx: float, cy: float, radius: float) -> None:
        r = max(3.0, float(radius))
        self.circles.append([round(float(cx), 2), round(float(cy), 2), round(r, 2)])
        self._redraw()

    def remove_nearest(self, x: float, y: float) -> bool:
        if not self.circles:
            return False
        dists = [math.hypot(c[0] - x, c[1] - y) for c in self.circles]
        idx = int(np.argmin(dists))
        if dists[idx] <= max(self.circles[idx][2] * 1.5, 25.0):
            self.circles.pop(idx)
            self._redraw()
            return True
        return False

    def reset(self) -> None:
        self.circles = [list(c) for c in self._initial]
        self._redraw()

    def _on_reset(self, _event) -> None:
        self.reset()

    def _on_accept(self, _event) -> None:
        import matplotlib.pyplot as plt
        self.accepted = True
        plt.close(self.fig)

    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        if event.button == 1:
            self._drag_origin = (float(event.xdata), float(event.ydata))
        elif event.button == 3:
            self.remove_nearest(float(event.xdata), float(event.ydata))

    def _on_motion(self, event) -> None:
        from matplotlib.patches import Circle

        if self._drag_origin is None or event.inaxes is not self.ax or event.xdata is None:
            return
        r = math.hypot(float(event.xdata) - self._drag_origin[0], float(event.ydata) - self._drag_origin[1])
        if self._preview_patch is not None:
            self._preview_patch.remove()
        self._preview_patch = Circle(self._drag_origin, radius=max(2.0, r), edgecolor="yellow", facecolor="none", ls="--", lw=1.5)
        self.ax.add_patch(self._preview_patch)
        self.fig.canvas.draw_idle()

    def _on_release(self, event) -> None:
        if self._drag_origin is None:
            return
        if self._preview_patch is not None:
            self._preview_patch.remove()
            self._preview_patch = None
        if event.inaxes is self.ax and event.xdata is not None and event.ydata is not None:
            r = math.hypot(float(event.xdata) - self._drag_origin[0], float(event.ydata) - self._drag_origin[1])
            if r >= 3.0:
                self.add_circle(self._drag_origin[0], self._drag_origin[1], r)
        self._drag_origin = None

    def _redraw(self) -> None:
        from matplotlib.patches import Circle

        for p in self._circle_patches:
            p.remove()
        self._circle_patches.clear()
        for cx, cy, rad in self.circles:
            patch = Circle((cx, cy), radius=rad, edgecolor="cyan", facecolor="none", lw=1.8)
            self.ax.add_patch(patch)
            self._circle_patches.append(patch)
        self.ax.set_title(f"Dust-Donut Picker ({len(self.circles)} circles) — Left-drag=Add | Right-click=Remove")
        self.fig.canvas.draw_idle()

    def save(self, path: str | Path) -> Path:
        return _save_figure_without_widgets(self.fig, self._widget_axes, path, dpi=140)


def pick_dust_donuts(
    norm_flat: np.ndarray,
    existing_circles: list[Any] | None = None,
    mode: str = "semi-auto",
    is_interactive: bool = False,
    save_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> list[list[float]]:
    """Run interactive or terminal-fallback dust-donut circle picker."""
    import matplotlib.pyplot as plt

    init_list = [[float(c[0]), float(c[1]), float(c[2])] for c in (existing_circles or [])]
    if str(mode).lower() == "auto":
        return init_list

    ctrl = DonutPickerController(norm_flat, init_list)
    if is_interactive:
        plt.show()
    else:
        if save_path is not None:
            ctrl.save(save_path)
            print(f"  [Donut Picker] Saved flat preview -> {save_path}")
        plt.close(ctrl.fig)
        print(f"  [Donut Picker] Existing circles: {ctrl.circles}")
        print("  Enter 'x,y,r' to add a circle (semicolon-separated for multiple), or Enter to keep:")
        try:
            raw = input("  > ").strip()
        except EOFError:
            raw = ""
        if raw:
            for item in raw.split(";"):
                parts = [p.strip() for p in item.split(",") if p.strip()]
                if len(parts) == 3:
                    try:
                        ctrl.circles.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    except ValueError:
                        pass

    if save_path is not None and is_interactive:
        ctrl2 = DonutPickerController(norm_flat, ctrl.circles, show_widgets=False)
        ctrl2.save(save_path)
        plt.close(ctrl2.fig)

    if config_path is not None and ctrl.circles != init_list:
        update_run_config_fields(
            config_path,
            {"preproc": {"donut_mask_circles": ctrl.circles, "enable_donut_mask": bool(ctrl.circles)}},
        )
    return ctrl.circles


# =====================================================================
# 2. Stage 5 — Interactive Target Confirmation
# =====================================================================

class TargetConfirmController:
    """3-panel target pre-confirmation widget (select candidate / keep / custom click)."""

    def __init__(
        self,
        data: np.ndarray,
        init_x: float,
        init_y: float,
        candidates: list[Mapping[str, Any]],
        pix_scale: float,
        search_radius_arcsec: float = 5.0,
        cutout_size_arcsec: float = 40.0,
        online_img: Any = None,
        target_name: str = "Target",
        show_widgets: bool = True,
    ):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        from matplotlib.widgets import Button

        self.data = np.asarray(data, dtype=float)
        self.init_x = float(init_x)
        self.init_y = float(init_y)
        self.candidates = list(candidates or [])
        self.pix_scale = float(pix_scale)
        self.action = "keep"
        self.selected_idx: int | None = 0 if self.candidates else None
        self.chosen_x = self.init_x
        self.chosen_y = self.init_y
        self.custom_mode = False
        self.accepted = False
        self._widget_axes: list[Any] = []

        ny, nx = self.data.shape
        vmin, vmax = _zscale_limits(self.data)
        search_r_px = search_radius_arcsec / max(1e-4, self.pix_scale)
        cut_px = max(20, int(round(cutout_size_arcsec / max(1e-4, self.pix_scale) / 2.0)))
        zoom_px = max(12, int(round(max(12.0, search_radius_arcsec * 2.5) / max(1e-4, self.pix_scale) / 2.0)))

        self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(1, 3, figsize=(18, 6.2))
        if show_widgets:
            self.fig.subplots_adjust(bottom=0.16)

        # Panel 1: Wide FITS
        self.ax1.imshow(self.data, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        self.ax1.set_xlim(max(0, int(round(init_x)) - cut_px), min(nx, int(round(init_x)) + cut_px))
        self.ax1.set_ylim(max(0, int(round(init_y)) - cut_px), min(ny, int(round(init_y)) + cut_px))
        self.ax1.scatter([init_x], [init_y], marker="+", color="red", s=220, lw=2, label="Initial")
        self.ax1.add_patch(Circle((init_x, init_y), radius=search_r_px, edgecolor="yellow", facecolor="none", ls="--", lw=1.3))
        self.ax1.set_title(f"1. {target_name} Wide FITS")

        # Panel 2: Archival
        if online_img is not None:
            self.ax2.imshow(online_img)
            self.ax2.set_title("2. Archival Pre-Burst")
        else:
            self.ax2.text(0.5, 0.5, "Archival Cutout Unavailable", ha="center", va="center", transform=self.ax2.transAxes)
            self.ax2.set_title("2. Archival (Offline)")
        self.ax2.set_xticks([])
        self.ax2.set_yticks([])

        # Panel 3: Zoom FITS
        self.ax3.imshow(self.data, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        self.ax3.set_xlim(max(0, int(round(init_x)) - zoom_px), min(nx, int(round(init_x)) + zoom_px))
        self.ax3.set_ylim(max(0, int(round(init_y)) - zoom_px), min(ny, int(round(init_y)) + zoom_px))
        self.ax3.scatter([init_x], [init_y], marker="+", color="red", s=260, lw=1.5, alpha=0.45, label="Initial")
        self.ax3.add_patch(Circle((init_x, init_y), radius=search_r_px, edgecolor="yellow", facecolor="none", ls="--", lw=1.2, alpha=0.45))

        for i, c in enumerate(self.candidates):
            self.ax3.scatter([c["x"]], [c["y"]], marker="o", facecolors="none", edgecolors="lime", s=180, lw=1.8)
            self.ax3.text(c["x"] + 1.0, c["y"] + 1.0, f"#{i + 1}", color="lime", fontsize=10, fontweight="bold")

        (self._sel_marker,) = self.ax3.plot([self.chosen_x], [self.chosen_y], marker="*", color="cyan", markersize=14, ls="none")
        self._update_title()

        # Buttons
        if show_widgets:
            ax_keep = self.fig.add_axes([0.14, 0.03, 0.14, 0.055])
            ax_adopt = self.fig.add_axes([0.32, 0.03, 0.16, 0.055])
            ax_custom = self.fig.add_axes([0.52, 0.03, 0.16, 0.055])
            ax_accept = self.fig.add_axes([0.72, 0.03, 0.14, 0.055])
            self._widget_axes = [ax_keep, ax_adopt, ax_custom, ax_accept]
            self.btn_keep = Button(ax_keep, "Keep Initial (k)")
            self.btn_adopt = Button(ax_adopt, "Adopt Refined (a)")
            self.btn_custom = Button(ax_custom, "Custom Center")
            self.btn_accept = Button(ax_accept, "Accept")

            self.btn_keep.on_clicked(lambda _e: self.choose_keep())
            self.btn_adopt.on_clicked(lambda _e: self.choose_candidate(1))
            self.btn_custom.on_clicked(lambda _e: self._toggle_custom())
            self.btn_accept.on_clicked(self._on_accept)
        else:
            self.btn_keep = None
            self.btn_adopt = None
            self.btn_custom = None
            self.btn_accept = None

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def choose_keep(self) -> None:
        self.action = "keep"
        self.custom_mode = False
        self.chosen_x, self.chosen_y = self.init_x, self.init_y
        self._refresh_marker()

    def choose_candidate(self, one_based_idx: int) -> bool:
        if not self.candidates or not (1 <= one_based_idx <= len(self.candidates)):
            return False
        self.action = "adopt"
        self.custom_mode = False
        self.selected_idx = one_based_idx - 1
        c = self.candidates[self.selected_idx]
        self.chosen_x, self.chosen_y = float(c["x"]), float(c["y"])
        self._refresh_marker()
        return True

    def choose_custom(self, x: float, y: float) -> None:
        self.action = "custom"
        self.custom_mode = False
        self.selected_idx = None
        self.chosen_x, self.chosen_y = float(x), float(y)
        self._refresh_marker()

    def _toggle_custom(self) -> None:
        self.custom_mode = not self.custom_mode
        self._update_title()
        self.fig.canvas.draw_idle()

    def _on_click(self, event) -> None:
        if event.inaxes is not self.ax3 or event.xdata is None or event.ydata is None:
            return
        cx, cy = float(event.xdata), float(event.ydata)
        if self.custom_mode:
            self.choose_custom(cx, cy)
            return
        if self.candidates:
            dists = [math.hypot(float(c["x"]) - cx, float(c["y"]) - cy) for c in self.candidates]
            best = int(np.argmin(dists))
            if dists[best] <= 6.0:
                self.choose_candidate(best + 1)

    def _on_key(self, event) -> None:
        key = str(event.key or "").lower()
        if key == "k":
            self.choose_keep()
        elif key == "a":
            self.choose_candidate(1)
        elif key.isdigit() and int(key) >= 1:
            self.choose_candidate(int(key))
        elif key == "enter":
            self._on_accept(event)

    def _on_accept(self, _event) -> None:
        import matplotlib.pyplot as plt
        self.accepted = True
        plt.close(self.fig)

    def _refresh_marker(self) -> None:
        self._sel_marker.set_data([self.chosen_x], [self.chosen_y])
        self._update_title()
        self.fig.canvas.draw_idle()

    def _update_title(self) -> None:
        extra = " [CLICK ZOOM FOR CUSTOM]" if self.custom_mode else ""
        self.ax3.set_title(f"3. Zoom [{self.action.upper()} ({self.chosen_x:.2f}, {self.chosen_y:.2f})]{extra}")

    def result(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "selected_candidate": (self.selected_idx + 1) if self.selected_idx is not None else None,
            "chosen_x": self.chosen_x,
            "chosen_y": self.chosen_y,
            "adopt_refined": self.action in ("adopt", "custom"),
        }

    def save(self, path: str | Path) -> Path:
        return _save_figure_without_widgets(self.fig, self._widget_axes, path, dpi=140)


def confirm_target_interactive(
    data: np.ndarray,
    init_x: float,
    init_y: float,
    candidates: list[Mapping[str, Any]],
    pix_scale: float,
    search_radius_arcsec: float = 5.0,
    cutout_size_arcsec: float = 40.0,
    online_img: Any = None,
    target_name: str = "Target",
    mode: str = "semi-auto",
    is_interactive: bool = False,
    save_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run interactive or terminal-fallback target confirmation."""
    import matplotlib.pyplot as plt

    if str(mode).lower() == "auto":
        ctrl = TargetConfirmController(
            data, init_x, init_y, candidates, pix_scale,
            search_radius_arcsec=search_radius_arcsec,
            cutout_size_arcsec=cutout_size_arcsec,
            online_img=online_img,
            target_name=target_name,
            show_widgets=False,
        )
        if save_path is not None:
            ctrl.save(save_path)
        plt.close(ctrl.fig)
        return ctrl.result()

    ctrl = TargetConfirmController(
        data, init_x, init_y, candidates, pix_scale,
        search_radius_arcsec=search_radius_arcsec,
        cutout_size_arcsec=cutout_size_arcsec,
        online_img=online_img,
        target_name=target_name,
        show_widgets=is_interactive,
    )
    if is_interactive:
        plt.show()
    else:
        if save_path is not None:
            ctrl.save(save_path)
            print(f"  [Target Confirm] Saved 3-panel cutout -> {save_path}")
        plt.close(ctrl.fig)
        print("  Target action: [k] keep initial | [a] adopt #1 | [1..N] candidate # (Enter = keep):")
        try:
            ans = input("  > ").strip().lower()
        except EOFError:
            ans = ""
        if ans == "a":
            ctrl.choose_candidate(1)
        elif ans.isdigit():
            ctrl.choose_candidate(int(ans))
        else:
            ctrl.choose_keep()

    res = ctrl.result()
    if save_path is not None:
        ctrl_out = TargetConfirmController(
            data, init_x, init_y, candidates, pix_scale,
            search_radius_arcsec=search_radius_arcsec,
            cutout_size_arcsec=cutout_size_arcsec,
            online_img=online_img,
            target_name=target_name,
            show_widgets=False,
        )
        ctrl_out.action = res["action"]
        ctrl_out.chosen_x = float(res["chosen_x"])
        ctrl_out.chosen_y = float(res["chosen_y"])
        ctrl_out._refresh_marker()
        ctrl_out.save(save_path)
        plt.close(ctrl_out.fig)

    if config_path is not None:
        update_run_config_fields(config_path, {"photometry": {"adopt_refined_coords": bool(res["adopt_refined"])}})
    return res


# =====================================================================
# 3. Stage 5 — Interactive Galaxy Segmentation & Core Refiner
# =====================================================================

class GalaxySegController:
    """2-panel galaxy segmentation refiner with NSIGMA/MIN_AREA/DILATE_PIX sliders + core circle."""

    def __init__(
        self,
        data: np.ndarray,
        recompute_mask_fn: Callable[[float, float, int, int, list[float] | None], np.ndarray],
        init_params: Mapping[str, Any],
        target_name: str = "Target",
        show_widgets: bool = True,
    ):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, Slider

        self.data = np.asarray(data, dtype=float)
        self.recompute_mask_fn = recompute_mask_fn
        self._init = {
            "nsigma": float(init_params.get("nsigma", 6.0)),
            "fwhm": float(init_params.get("fwhm", 9.0)),
            "min_area": int(init_params.get("min_area", 300)),
            "dilate_pix": int(init_params.get("dilate_pix", 20)),
            "core_circle": list(init_params["core_circle"]) if init_params.get("core_circle") else None,
        }
        self.params = dict(self._init)
        self.core_mode = False
        self._drag_origin: tuple[float, float] | None = None
        self._core_patch = None
        self.mask = self._compute_mask()
        self.accepted = False
        self._widget_axes: list[Any] = []

        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(14, 7.2))
        self._vmin, self._vmax = _zscale_limits(self.data)
        self.target_name = target_name

        if show_widgets:
            self.fig.subplots_adjust(bottom=0.28)
            ax_ns = self.fig.add_axes([0.14, 0.17, 0.72, 0.03])
            ax_ar = self.fig.add_axes([0.14, 0.12, 0.72, 0.03])
            ax_di = self.fig.add_axes([0.14, 0.07, 0.72, 0.03])
            ax_co = self.fig.add_axes([0.18, 0.015, 0.18, 0.04])
            ax_re = self.fig.add_axes([0.42, 0.015, 0.14, 0.04])
            ax_ac = self.fig.add_axes([0.62, 0.015, 0.14, 0.04])
            self._widget_axes = [ax_ns, ax_ar, ax_di, ax_co, ax_re, ax_ac]

            self.sl_nsigma = Slider(ax_ns, "NSIGMA", 1.5, 15.0, valinit=self.params["nsigma"], valstep=0.5)
            self.sl_area = Slider(ax_ar, "MIN_AREA", 50, 2000, valinit=self.params["min_area"], valstep=50)
            self.sl_dilate = Slider(ax_di, "DILATE_PIX", 0, 60, valinit=self.params["dilate_pix"], valstep=1)

            self.btn_core = Button(ax_co, "Core Circle")
            self.btn_reset = Button(ax_re, "Reset")
            self.btn_accept = Button(ax_ac, "Accept")

            self.sl_nsigma.on_changed(self._on_slider)
            self.sl_area.on_changed(self._on_slider)
            self.sl_dilate.on_changed(self._on_slider)
            self.btn_core.on_clicked(lambda _e: setattr(self, "core_mode", not self.core_mode))
            self.btn_reset.on_clicked(self._on_reset)
            self.btn_accept.on_clicked(self._on_accept)
        else:
            self.sl_nsigma = None
            self.sl_area = None
            self.sl_dilate = None
            self.btn_core = None
            self.btn_reset = None
            self.btn_accept = None

        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self._redraw()

    def _compute_mask(self) -> np.ndarray:
        return np.asarray(
            self.recompute_mask_fn(
                self.params["nsigma"],
                self.params["fwhm"],
                self.params["min_area"],
                self.params["dilate_pix"],
                self.params["core_circle"],
            ),
            dtype=bool,
        )

    def set_params(self, nsigma: float | None = None, min_area: int | None = None, dilate_pix: int | None = None, core_circle: list[float] | None = None) -> None:
        if nsigma is not None:
            self.params["nsigma"] = float(nsigma)
        if min_area is not None:
            self.params["min_area"] = int(min_area)
        if dilate_pix is not None:
            self.params["dilate_pix"] = int(dilate_pix)
        if core_circle is not None:
            self.params["core_circle"] = [round(float(v), 2) for v in core_circle]
        self.mask = self._compute_mask()
        self._redraw()

    def _on_slider(self, _val) -> None:
        self.params["nsigma"] = float(self.sl_nsigma.val)
        self.params["min_area"] = int(self.sl_area.val)
        self.params["dilate_pix"] = int(self.sl_dilate.val)
        self.mask = self._compute_mask()
        self._redraw()

    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax1 or event.xdata is None or event.ydata is None:
            return
        if event.button == 3:
            self.params["core_circle"] = None
            self.mask = self._compute_mask()
            self._redraw()
        elif event.button == 1 and self.core_mode:
            self._drag_origin = (float(event.xdata), float(event.ydata))

    def _on_release(self, event) -> None:
        if self._drag_origin is None:
            return
        if event.inaxes is self.ax1 and event.xdata is not None and event.ydata is not None:
            r = math.hypot(float(event.xdata) - self._drag_origin[0], float(event.ydata) - self._drag_origin[1])
            if r >= 5.0:
                self.params["core_circle"] = [round(self._drag_origin[0], 2), round(self._drag_origin[1], 2), round(r, 2)]
                self.core_mode = False
                self.mask = self._compute_mask()
                self._redraw()
        self._drag_origin = None

    def _on_reset(self, _event) -> None:
        self.params = dict(self._init)
        self.sl_nsigma.set_val(self.params["nsigma"])
        self.sl_area.set_val(self.params["min_area"])
        self.sl_dilate.set_val(self.params["dilate_pix"])
        self.mask = self._compute_mask()
        self._redraw()

    def _on_accept(self, _event) -> None:
        import matplotlib.pyplot as plt
        self.accepted = True
        plt.close(self.fig)

    def _redraw(self) -> None:
        from matplotlib.patches import Circle

        self.ax1.clear()
        self.ax2.clear()
        self.ax1.imshow(self.data, cmap="gray", origin="lower", vmin=self._vmin, vmax=self._vmax)
        pct = 100.0 * float(np.sum(self.mask)) / max(1, self.mask.size)
        if np.any(self.mask):
            overlay = np.zeros((*self.data.shape, 4), dtype=float)
            overlay[self.mask] = [1.0, 0.0, 0.0, 0.35]
            self.ax1.imshow(overlay, origin="lower")
            self.ax1.contour(self.mask.astype(float), levels=[0.5], colors="cyan", linewidths=1.3)
        if self.params["core_circle"]:
            cx, cy, cr = self.params["core_circle"]
            self.ax1.add_patch(Circle((cx, cy), radius=cr, edgecolor="yellow", facecolor="none", lw=2.0, ls="--"))
        self.ax1.set_title(f"{self.target_name} Segmentation ({pct:.1f}% masked)")
        self.ax2.imshow(self.mask.astype(float), cmap="inferno", origin="lower", vmin=0, vmax=1)
        self.ax2.set_title(f"Mask: nsigma={self.params['nsigma']:.1f}, area={self.params['min_area']}, dilate={self.params['dilate_pix']}")
        self.fig.canvas.draw_idle()

    def save(self, path: str | Path) -> Path:
        return _save_figure_without_widgets(self.fig, self._widget_axes, path, dpi=140)


def refine_galaxy_segmentation(
    data: np.ndarray,
    recompute_mask_fn: Callable[[float, float, int, int, list[float] | None], np.ndarray],
    init_params: Mapping[str, Any],
    mode: str = "semi-auto",
    is_interactive: bool = False,
    save_path: str | Path | None = None,
    config_path: str | Path | None = None,
    target_name: str = "Target",
) -> tuple[dict[str, Any], np.ndarray]:
    """Run interactive slider or terminal-fallback galaxy segmentation refiner."""
    import matplotlib.pyplot as plt

    if str(mode).lower() == "auto":
        ctrl = GalaxySegController(data, recompute_mask_fn, init_params, target_name=target_name, show_widgets=False)
        if save_path is not None:
            ctrl.save(save_path)
        plt.close(ctrl.fig)
        return ctrl.params, ctrl.mask

    ctrl = GalaxySegController(data, recompute_mask_fn, init_params, target_name=target_name, show_widgets=is_interactive)
    if is_interactive:
        plt.show()
    else:
        if save_path is not None:
            ctrl.save(save_path)
            print(f"  [Galaxy Seg] Saved preview -> {save_path}")
        plt.close(ctrl.fig)
        print(
            f"  [Galaxy Seg] Current: nsigma={ctrl.params['nsigma']}, "
            f"min_area={ctrl.params['min_area']}, dilate_pix={ctrl.params['dilate_pix']}"
        )
        print("  Enter 'nsigma,min_area,dilate_pix' to adjust, or press Enter to accept:")
        try:
            raw = input("  > ").strip()
        except EOFError:
            raw = ""
        if raw:
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            if len(parts) == 3:
                try:
                    ctrl.set_params(nsigma=float(parts[0]), min_area=int(parts[1]), dilate_pix=int(parts[2]))
                except ValueError:
                    pass

    if save_path is not None:
        ctrl_out = GalaxySegController(data, recompute_mask_fn, ctrl.params, target_name=target_name, show_widgets=False)
        ctrl_out.save(save_path)
        plt.close(ctrl_out.fig)

    if config_path is not None:
        update_run_config_fields(config_path, {"photometry": {"galaxy_seg": dict(ctrl.params)}})
    return ctrl.params, ctrl.mask


# =====================================================================
# 4. Stage 5 — Interactive ZP Star Review
# =====================================================================

class ZPReviewController:
    """2-panel ZP star review widget: click any star on either panel to toggle rejection."""

    def __init__(
        self,
        image_data: np.ndarray,
        zp_table: Any,
        recompute_zp_fn: Callable[[set[int]], tuple[float, float, float, int]],
        catalog_name: str = "Catalog",
        show_widgets: bool = True,
    ):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.image_data = np.asarray(image_data, dtype=float)
        self.zp_table = zp_table
        self.recompute_zp_fn = recompute_zp_fn
        self.catalog_name = catalog_name

        has_manual = "manual_reject" in zp_table.colnames
        self._init_rejected = {i for i, r in enumerate(zp_table) if has_manual and bool(r["manual_reject"])}
        self.rejected: set[int] = set(self._init_rejected)
        self.master_zp, self.master_zp_err, self.rms, self.n_used = self.recompute_zp_fn(self.rejected)
        self.accepted = False
        self._widget_axes: list[Any] = []

        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(15, 7.0))
        self._vmin, self._vmax = _zscale_limits(self.image_data)
        self._pick_indices: list[int] = []

        if show_widgets:
            self.fig.subplots_adjust(bottom=0.14)
            ax_reset = self.fig.add_axes([0.30, 0.03, 0.14, 0.05])
            ax_accept = self.fig.add_axes([0.56, 0.03, 0.14, 0.05])
            self._widget_axes = [ax_reset, ax_accept]
            self.btn_reset = Button(ax_reset, "Reset")
            self.btn_accept = Button(ax_accept, "Accept")
            self.btn_reset.on_clicked(self._on_reset)
            self.btn_accept.on_clicked(self._on_accept)
        else:
            self.btn_reset = None
            self.btn_accept = None

        self.fig.canvas.mpl_connect("pick_event", self._on_pick)
        self._redraw()

    def toggle_star(self, zero_based_idx: int) -> None:
        if zero_based_idx < 0 or zero_based_idx >= len(self.zp_table):
            return
        if zero_based_idx in self.rejected:
            self.rejected.remove(zero_based_idx)
        else:
            self.rejected.add(zero_based_idx)
        self.master_zp, self.master_zp_err, self.rms, self.n_used = self.recompute_zp_fn(self.rejected)
        self._redraw()

    def reset(self) -> None:
        self.rejected = set(self._init_rejected)
        self.master_zp, self.master_zp_err, self.rms, self.n_used = self.recompute_zp_fn(self.rejected)
        self._redraw()

    def _on_reset(self, _event) -> None:
        self.reset()

    def _on_accept(self, _event) -> None:
        import matplotlib.pyplot as plt
        self.accepted = True
        plt.close(self.fig)

    def _on_pick(self, event) -> None:
        ind = getattr(event, "ind", None)
        if ind is None or len(ind) == 0:
            return
        pos = int(ind[0])
        if 0 <= pos < len(self._pick_indices):
            self.toggle_star(self._pick_indices[pos])

    def _redraw(self) -> None:
        self.ax1.clear()
        self.ax2.clear()
        self.ax1.imshow(self.image_data, cmap="gray", origin="lower", vmin=self._vmin, vmax=self._vmax)

        has_auto = "auto_reject" in self.zp_table.colnames
        xs, ys, insts, refs, cols, idxs = [], [], [], [], [], []
        for i, row in enumerate(self.zp_table):
            is_auto = has_auto and row["auto_reject"] != ""
            is_clip = bool(row["clipped"])
            is_man = i in self.rejected
            if is_auto or is_clip:
                continue
            xs.append(float(row["xcenter"]))
            ys.append(float(row["ycenter"]))
            insts.append(float(row["m_inst"]))
            refs.append(float(row["m_ref"]))
            cols.append("magenta" if is_man else "lime")
            idxs.append(i)

        self._pick_indices = idxs
        if idxs:
            self.ax1.scatter(xs, ys, s=160, facecolors="none", edgecolors=cols, lw=2.0, picker=8)
            for x, y, i, c in zip(xs, ys, idxs, cols):
                self.ax1.text(x + 12, y + 12, f"{i + 1}", color=c, fontsize=9, fontweight="bold")

            self.ax2.scatter(insts, refs, s=75, c=cols, edgecolor="black", zorder=5, picker=8)
            for mi, mr, i in zip(insts, refs, idxs):
                self.ax2.annotate(f"#{i + 1}", (mi, mr), textcoords="offset points", xytext=(6, -4), fontsize=9)

            used_inst = [mi for mi, i in zip(insts, idxs) if i not in self.rejected]
            if used_inst and math.isfinite(self.master_zp):
                x_fit = np.array([min(used_inst) - 0.2, max(used_inst) + 0.2])
                self.ax2.plot(x_fit, x_fit + self.master_zp, color="red", ls="--", lw=2.0, label=f"ZP={self.master_zp:.3f}")

        self.ax1.set_title(f"Click Stars to Toggle ({self.n_used} used)")
        self.ax1.set_xlabel("X (pixels)")
        self.ax1.set_ylabel("Y (pixels)")
        self.ax2.set_title(f"ZP = {self.master_zp:.4f} ± {self.master_zp_err:.4f} | RMS={self.rms:.4f} | N={self.n_used}")
        self.ax2.set_xlabel(r"Instrumental Mag ($m_{\rm inst}$)")
        self.ax2.set_ylabel(f"{self.catalog_name} Ref Mag")
        self.ax2.grid(True, ls=":", alpha=0.5)
        self.fig.canvas.draw_idle()

    def save(self, path: str | Path) -> Path:
        return _save_figure_without_widgets(self.fig, self._widget_axes, path, dpi=140)


def review_zero_point_stars(
    image_data: np.ndarray,
    zp_table: Any,
    recompute_zp_fn: Callable[[set[int]], tuple[float, float, float, int]],
    mode: str = "semi-auto",
    is_interactive: bool = False,
    save_path: str | Path | None = None,
    config_path: str | Path | None = None,
    catalog_name: str = "Catalog",
    manual_reject_stars: Any = None,
) -> tuple[set[int], float, float]:
    """Run interactive click-to-toggle or terminal-fallback ZP star review."""
    import matplotlib.pyplot as plt

    if str(mode).lower() == "auto" or manual_reject_stars == "skip" or isinstance(manual_reject_stars, (list, tuple)):
        has_manual = "manual_reject" in zp_table.colnames
        rej = {i for i, r in enumerate(zp_table) if has_manual and bool(r["manual_reject"])}
        zp, zpe, _, _ = recompute_zp_fn(rej)
        return rej, zp, zpe

    ctrl = ZPReviewController(image_data, zp_table, recompute_zp_fn, catalog_name=catalog_name, show_widgets=is_interactive)
    if is_interactive:
        plt.show()
    else:
        if save_path is not None:
            ctrl.save(save_path)
        plt.close(ctrl.fig)
        print("\n  Enter star numbers to REJECT (comma-separated), or press Enter to accept all:")
        print("  Example: 3,5,7   |   Look for ⚠ flags above")
        try:
            raw = input("  > ").strip()
        except EOFError:
            raw = ""
        if raw:
            for tok in raw.split(","):
                tok = tok.strip()
                if tok.isdigit():
                    idx = int(tok) - 1
                    if 0 <= idx < len(zp_table):
                        ctrl.rejected.add(idx)
            ctrl.master_zp, ctrl.master_zp_err, ctrl.rms, ctrl.n_used = recompute_zp_fn(ctrl.rejected)

    if save_path is not None:
        ctrl_out = ZPReviewController(image_data, zp_table, recompute_zp_fn, catalog_name=catalog_name, show_widgets=False)
        ctrl_out.rejected = set(ctrl.rejected)
        ctrl_out.master_zp, ctrl_out.master_zp_err, ctrl_out.rms, ctrl_out.n_used = recompute_zp_fn(ctrl.rejected)
        ctrl_out._redraw()
        ctrl_out.save(save_path)
        plt.close(ctrl_out.fig)

    if config_path is not None:
        one_based = sorted(i + 1 for i in ctrl.rejected)
        update_run_config_fields(config_path, {"photometry": {"zp": {"manual_reject_stars": one_based}}})

    return ctrl.rejected, ctrl.master_zp, ctrl.master_zp_err


# =====================================================================
# PRE-FLIGHT CONFIG & FITS HEADER INSPECTOR GUI (semi-auto mode)
# =====================================================================

_PREPHOT_TABS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Target & Discovery",
        (
            "target.name", "target.ra", "target.dec", "target.grb_t0",
            "raw_dir", "work_dir", "instrument.preset", "instrument.readout_mode",
            "instrument.detector_params_mode", "instrument.manual_gain",
            "instrument.manual_rdnoise", "instrument.manual_saturation",
            "layout", "preproc.science_input_mode", "preproc.bias_pattern",
            "preproc.flat_pattern", "preproc.science_pattern", "preproc.cube_pattern",
            "classifier.auto_confirm", "classifier.flat_min_adu", "classifier.flat_max_adu_frac",
        ),
    ),
    (
        "Stage 1 & 2 (Bias/Flat)",
        (
            "preproc.backend", "preproc.enable_trim", "preproc.trim_mode", "preproc.trim",
            "preproc.trim_max_px", "preproc.apply_illum_flatten",
            "preproc.illum_box_size", "preproc.auto_detect_donuts", "preproc.donut_sigma_thresh",
            "preproc.enable_donut_mask", "preproc.interactive_donuts", "preproc.donut_mask_circles",
            "preproc.enable_superflat", "preproc.use_superflat_for_science",
            "preproc.superflat_min_frames", "preproc.bpm_flat_thresh",
            "preproc.bias_combine", "preproc.bias_reject", "preproc.bias_nlow", "preproc.bias_nhigh",
            "preproc.flat_combine", "preproc.flat_reject", "preproc.flat_lsigma",
            "preproc.flat_hsigma", "preproc.flat_scale", "preproc.slice_dimension",
            "cosmic_ray.sigclip", "cosmic_ray.objlim",
        ),
    ),
    (
        "Stage 3 (Align/Stack)",
        (
            "stack.align_crop_frac", "stack.combine", "stack.reject", "inputs.cr_cleaned_dir",
        ),
    ),
    (
        "Stage 4 (WCS)",
        (
            "plate_solve.solver", "plate_solve.fallback_order", "plate_solve.strict",
            "plate_solve.astrometry_ref_image", "plate_solve.search_radius_deg",
            "plate_solve.scale_tolerance", "plate_solve.timeout_sec",
            "plate_solve.downsample", "plate_solve.tweak_order",
            "plate_solve.save_finding_chart", "plate_solve.finding_chart_fov_arcsec",
            "inputs.stacked_image",
        ),
    ),
)

_PHOT_TABS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Target & Input",
        (
            "target.name", "target.ra", "target.dec", "target.grb_t0",
            "photometry.input_image", "inputs.wcs_image", "photometry.force_coords",
            "photometry.force_centroid", "photometry.adopt_refined_coords",
            "photometry.match_radius_pix", "photometry.match_radius_arcsec",
        ),
    ),
    (
        "Detector & Detection",
        (
            "instrument.detector_params_mode", "photometry.gain_override",
            "photometry.rdnoise_override", "photometry.n_combine_override",
            "photometry.saturate_override", "photometry.frames_count_mode",
            "photometry.frames_avg", "photometry.frames_sum",
            "photometry.fwhm_catalog", "photometry.fwhm_search_radius_arcmin",
            "photometry.fwhm_init", "photometry.detect_sigma",
            "photometry.filter_extended", "photometry.max_chi", "photometry.max_sharp_abs",
        ),
    ),
    (
        "PSF & Galaxy",
        (
            "science_mode", "photometry.variable_psf", "photometry.psf_selection_mode",
            "photometry.psf_iterations", "photometry.max_psf_stars", "photometry.psf_faint_mag",
            "photometry.psf_min_stars", "photometry.psf_max_stars", "photometry.psf_edge_margin",
            "photometry.psf_max_ellip", "photometry.psf_conc_tol", "photometry.psf_peak_frac_max",
            "photometry.psf_min_snr", "photometry.gaia_max_ruwe", "photometry.gaia_max_aen",
            "photometry.daophot_fi_mult", "photometry.daophot_ps_mult",
            "photometry.allstar_fi_mult", "photometry.allstar_is_mult", "photometry.allstar_os_const",
            "photometry.galaxy_seg.enable", "photometry.galaxy_seg.nsigma",
            "photometry.galaxy_seg.fwhm", "photometry.galaxy_seg.min_area",
            "photometry.galaxy_seg.dilate_pix", "photometry.galaxy_seg.core_circle",
            "photometry.unresolved_galaxy.use_neighbor_subtracted",
            "photometry.unresolved_galaxy.exclude_radius_fwhm",
            "photometry.unresolved_galaxy.kron_scale",
            "photometry.unresolved_galaxy.cog_max_fwhm",
            "photometry.unresolved_galaxy.ap_zp_radius_fwhm",
        ),
    ),
    (
        "Zero-Point & UL",
        (
            "photometry.calibration_system", "photometry.direct_vega_catalog",
            "photometry.zp.min_stars", "photometry.zp.max_chi", "photometry.zp.max_sharp_abs",
            "photometry.zp.max_merr", "photometry.zp.max_scatter_mag", "photometry.zp.max_ps1_std",
            "photometry.zp.query_radius_arcmin", "photometry.zp.ref_mag_bright",
            "photometry.zp.ref_mag_faint", "photometry.zp.ref_mag_err_max",
            "photometry.zp.match_radius_as", "photometry.zp.vizier_row_limit",
            "photometry.zp.galaxy_excl_radius_arcsec", "photometry.zp.edge_excl_margin_pixels",
            "photometry.zp.use_gaia_filter", "photometry.zp.min_ps1_npt",
            "photometry.zp.color_gr_min", "photometry.zp.color_gr_max",
            "photometry.zp.gaia_bprp_min", "photometry.zp.gaia_bprp_max",
            "photometry.zp.faint_fallback_mag", "photometry.zp.adaptive_chi",
            "photometry.zp.enable_color_term", "photometry.zp.zp_sys_floor",
            "photometry.zp.manual_reject_stars", "photometry.ul_n_sky_sites",
            "photometry.photo_a1_mult", "photometry.photo_aperture_mult",
            "photometry.photo_ac_mult", "photometry.photo_os_const",
        ),
    ),
    (
        "AutoPhOT (5b)",
        (
            "photometry_engine", "autophot.catalog", "autophot.subtract",
            "autophot.template", "autophot.fixed_coords", "autophot.cutout_arcmin",
            "autophot.detection_limit",
        ),
    ),
)

_CHOICE_OPTIONS: dict[str, tuple[str, ...]] = {
    "layout": ("per_filter", "mixed_night"),
    "mode": ("semi-auto", "auto"),
    "science_mode": ("grb", "unresolved_galaxy", "resolved_galaxy"),
    "photometry_engine": ("daophot", "autophot", "both", "none"),
    "instrument.detector_params_mode": ("auto", "fits_header", "manual"),
    "preproc.science_input_mode": ("unstacked", "cube"),
    "preproc.backend": ("auto", "python", "pyraf"),
    "preproc.trim_mode": ("auto", "header", "manual"),
    "preproc.bias_combine": ("average", "median", "sum"),
    "preproc.bias_reject": ("minmax", "sigclip", "avsigclip"),
    "preproc.flat_combine": ("median", "average", "sum"),
    "preproc.flat_reject": ("avsigclip", "sigclip", "minmax"),
    "preproc.flat_scale": ("mode", "mean", "median", "none"),
    "stack.combine": ("average", "median", "sum"),
    "stack.reject": ("ccdclip", "avsigclip", "none"),
    "plate_solve.solver": ("auto", "astap", "astrometry_local", "ref_image", "astrometry_online"),
    "photometry.calibration_system": ("auto", "Pan-STARRS", "SDSS", "Gaia", "DIRECT_VEGA"),
    "photometry.direct_vega_catalog": ("APASS", "Landolt", "Gaia"),
    "photometry.frames_count_mode": ("auto_avg", "auto_sum", "manual"),
    "photometry.fwhm_catalog": ("Gaia", "Pan-STARRS", "locus_only"),
    "photometry.variable_psf": ("auto", "0", "1", "2", "-1"),
    "photometry.psf_selection_mode": ("robust", "pick"),
    "photometry.zp.enable_color_term": ("auto", "True", "False"),
    "autophot.catalog": ("auto", "panstarrs", "sdss", "gaia", "apass", "legacy"),
}


class HoverToolTip:
    """Stdlib tkinter hover tooltip with ~350 ms delay and screen-bounds clamping."""

    def __init__(
        self,
        widget: Any,
        text: str | Callable[[], str],
        delay_ms: int = 350,
        on_hover: Callable[[str], None] | None = None,
    ) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = int(delay_ms)
        self.on_hover = on_hover
        self._after_id: Any = None
        self._tipwin: Any = None
        if widget is not None and hasattr(widget, "bind"):
            widget.bind("<Enter>", self._on_enter, add="+")
            widget.bind("<Leave>", self._on_leave, add="+")
            widget.bind("<ButtonPress>", self._on_leave, add="+")

    def format_text(self) -> str:
        return self.text() if callable(self.text) else str(self.text)

    def _on_enter(self, _event: Any = None) -> None:
        txt = self.format_text()
        if self.on_hover is not None:
            self.on_hover(txt)
        self.cancel()
        if hasattr(self.widget, "after"):
            self._after_id = self.widget.after(self.delay_ms, self._show)

    def _on_leave(self, _event: Any = None) -> None:
        self.cancel()
        self._hide()

    def cancel(self) -> None:
        if self._after_id is not None and hasattr(self.widget, "after_cancel"):
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
        self._after_id = None

    def _hide(self) -> None:
        if self._tipwin is not None:
            try:
                self._tipwin.destroy()
            except Exception:
                pass
            self._tipwin = None

    def _show(self) -> None:
        import tkinter as tk

        self._hide()
        txt = self.format_text()
        if not txt:
            return
        try:
            tw = tk.Toplevel(self.widget)
            tw.wm_overrideredirect(True)
            lbl = tk.Label(
                tw,
                text=txt,
                justify="left",
                background="#ffffe1",
                foreground="#111111",
                relief="solid",
                borderwidth=1,
                padx=8,
                pady=5,
                wraplength=440,
                font=("TkDefaultFont", 9),
            )
            lbl.pack()
            tw.update_idletasks()
            sw = tw.winfo_screenwidth()
            sh = tw.winfo_screenheight()
            w = tw.winfo_reqwidth()
            h = tw.winfo_reqheight()
            x = self.widget.winfo_rootx() + 14
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            if x + w > sw - 8:
                x = max(8, sw - w - 8)
            if y + h > sh - 8:
                y = max(8, self.widget.winfo_rooty() - h - 4)
            tw.wm_geometry(f"+{x}+{y}")
            self._tipwin = tw
        except Exception:
            self._tipwin = None


class TreeviewHoverToolTip(HoverToolTip):
    """Hover tooltip for ttk.Treeview rows tracking <Motion> and <<TreeviewSelect>>."""

    def __init__(
        self,
        treeview: Any,
        text_for_item_fn: Callable[[str], str],
        delay_ms: int = 350,
        on_hover: Callable[[str], None] | None = None,
    ) -> None:
        self._text_for_item_fn = text_for_item_fn
        self._last_row: str = ""
        self._last_xy: tuple[int, int] = (0, 0)
        super().__init__(treeview, text="", delay_ms=delay_ms, on_hover=on_hover)
        if treeview is not None and hasattr(treeview, "bind"):
            treeview.bind("<Motion>", self._on_motion, add="+")
            treeview.bind("<<TreeviewSelect>>", self._on_select, add="+")

    def format_text(self) -> str:
        if not self._last_row:
            return ""
        return self._text_for_item_fn(self._last_row)

    def _on_motion(self, event: Any) -> None:
        row = self.widget.identify_row(event.y) if hasattr(self.widget, "identify_row") else ""
        self._last_xy = (getattr(event, "x_root", 0), getattr(event, "y_root", 0))
        if not row:
            self._last_row = ""
            self.cancel()
            self._hide()
            return
        if row != self._last_row:
            self._last_row = row
            self._hide()
            txt = self.format_text()
            if self.on_hover is not None and txt:
                self.on_hover(txt)
            self.cancel()
            if hasattr(self.widget, "after"):
                self._after_id = self.widget.after(self.delay_ms, self._show)

    def _on_select(self, _event: Any = None) -> None:
        if hasattr(self.widget, "selection"):
            sel = self.widget.selection()
            if sel:
                self._last_row = sel[0]
                txt = self.format_text()
                if self.on_hover is not None and txt:
                    self.on_hover(txt)

    def _show(self) -> None:
        super()._show()
        if self._tipwin is not None and self._last_xy != (0, 0):
            try:
                self._tipwin.update_idletasks()
                sw = self._tipwin.winfo_screenwidth()
                sh = self._tipwin.winfo_screenheight()
                w = self._tipwin.winfo_reqwidth()
                h = self._tipwin.winfo_reqheight()
                x = min(self._last_xy[0] + 16, max(8, sw - w - 8))
                y = min(self._last_xy[1] + 14, max(8, sh - h - 8))
                self._tipwin.wm_geometry(f"+{x}+{y}")
            except Exception:
                pass


def _get_dotted_value(cfg: Mapping[str, Any], key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def trim_dict_to_box_values(trim_val: Any) -> dict[str, str]:
    """Convert `preproc.trim` (None or partial dict) into string values for Top/Right/Bottom/Left boxes."""
    src = trim_val if isinstance(trim_val, Mapping) else {}
    out: dict[str, str] = {}
    for side in ("top", "right", "bottom", "left"):
        v = src.get(side)
        out[side] = "0" if v is None else str(int(v))
    return out


def parse_trim_box_values(
    box_raw: Mapping[str, Any],
    orig_val: Any = None,
    trim_mode: str = "auto",
) -> dict[str, int] | None:
    """Validate and serialize 4-box Top/Right/Bottom/Left inputs into `{bottom, left, top, right}` or `None`."""
    parsed: dict[str, int] = {}
    for side in ("top", "right", "bottom", "left"):
        raw = box_raw.get(side, "")
        s = "" if raw is None else str(raw).strip()
        if s == "":
            parsed[side] = 0
            continue
        if not s.isdigit():
            raise ValueError(
                f"Trim margin '{side.title()}' must be a non-negative integer (got {raw!r})."
            )
        val = int(s)
        if val < 0:
            raise ValueError(
                f"Trim margin '{side.title()}' must be a non-negative integer (got {raw!r})."
            )
        parsed[side] = val

    mode_l = str(trim_mode or "auto").strip().lower()
    if all(v == 0 for v in parsed.values()) and orig_val is None and mode_l in ("auto", "header"):
        return None
    return {
        "bottom": parsed["bottom"],
        "left": parsed["left"],
        "top": parsed["top"],
        "right": parsed["right"],
    }


def _parse_widget_value(raw_str: str, current_val: Any, key: str = "") -> Any:
    """Parse a GUI string back into Python type matching current_val / key schema."""
    import yaml

    s = raw_str.strip()
    if s == "" or s.lower() in ("none", "null"):
        return None
    if isinstance(current_val, bool):
        return s.lower() in ("1", "true", "yes", "on")
    if isinstance(current_val, int) and not isinstance(current_val, bool):
        try:
            return int(float(s))
        except ValueError:
            return current_val
    if isinstance(current_val, float):
        try:
            return float(s)
        except ValueError:
            return current_val
    if isinstance(current_val, (list, dict)) or s.startswith("[") or s.startswith("{"):
        try:
            parsed = yaml.safe_load(s)
            if isinstance(parsed, (list, dict)) or current_val is None:
                return parsed
        except Exception:
            pass
    if key == "photometry.variable_psf":
        if s.lower() == "auto":
            return "auto"
        try:
            return int(s)
        except ValueError:
            return s
    if key == "photometry.zp.enable_color_term":
        if s.lower() == "auto":
            return "auto"
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
    if key.endswith("_override"):
        try:
            return int(s) if key == "photometry.n_combine_override" else float(s)
        except ValueError:
            return None
    if key in (
        "target.name",
        "target.ra",
        "target.dec",
        "target.grb_t0",
        "filter",
        "work_dir",
        "raw_dir",
        "mode",
        "science_mode",
        "photometry_engine",
        "layout",
    ) or isinstance(current_val, str):
        return s
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if "_" not in s:
        try:
            if "." in s or "e" in s.lower():
                return float(s)
            return int(s)
        except ValueError:
            pass
    return s


def _inspect_fits_header_for_gui(
    cfg: Mapping[str, Any],
    band: str,
    phase: str,
    resolved_image: Path | None = None,
) -> dict[str, Any]:
    """Read detector, exposure, and WCS pixel scale keywords from FITS header."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    fits_path: Path | None = Path(resolved_image) if resolved_image and Path(resolved_image).is_file() else None
    if fits_path is None and phase == "prephotometry":
        raw_dir = Path(str(cfg.get("raw_dir") or ".")).expanduser()
        if raw_dir.is_dir():
            cands = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in (".fit", ".fits", ".fts"))
            for p in cands:
                try:
                    hdr = fits.getheader(p, 0)
                    for _card in hdr.cards:
                        try:
                            _card.verify("silentfix")
                        except Exception:
                            pass
                    imgtyp = str(hdr.get("IMAGETYP") or hdr.get("OBSTYPE") or "").lower()
                    if any(t in imgtyp for t in ("bias", "zero", "flat", "dark")):
                        continue
                    fits_path = p
                    break
                except Exception:
                    continue

    info: dict[str, Any] = {
        "fits_path": str(fits_path) if fits_path else None,
        "header": None,
        "exptime": None,
        "filter": band,
        "pixel_scale_arcsec": None,
        "n_combine_hdr": None,
        "combine_hdr": None,
        "saturate_hdr": None,
    }
    if fits_path is None or not fits_path.is_file():
        return info

    try:
        hdr = fits.getheader(fits_path, 0)
        for _card in hdr.cards:
            try:
                _card.verify("silentfix")
            except Exception:
                pass
    except Exception:
        return info

    info["header"] = hdr
    for k in ("EXPTIME", "EXPOSURE"):
        if k in hdr:
            try:
                info["exptime"] = float(hdr[k])
                break
            except (TypeError, ValueError):
                pass
    if hdr.get("FILTER"):
        info["filter"] = str(hdr.get("FILTER")).strip()
    if hdr.get("SATURATE") is not None:
        try:
            info["saturate_hdr"] = float(hdr["SATURATE"])
        except (TypeError, ValueError):
            pass

    for k, def_cm in (("NCOMBINE", "average"), ("NFRAMES", "average"), ("NSUM", "sum")):
        if k in hdr:
            try:
                v = int(float(hdr[k]))
                if v >= 1:
                    info["n_combine_hdr"] = v
                    info["combine_hdr"] = str(hdr.get("COMBINE") or def_cm).strip().lower()
                    break
            except (TypeError, ValueError):
                pass
    if info["n_combine_hdr"] is None:
        imcmb_cnt = sum(1 for k in hdr.keys() if str(k).upper().startswith("IMCMB"))
        if imcmb_cnt >= 1:
            info["n_combine_hdr"] = imcmb_cnt
            info["combine_hdr"] = str(hdr.get("COMBINE") or "average").strip().lower()

    try:
        w = WCS(hdr, naxis=2)
        if w.has_celestial:
            info["pixel_scale_arcsec"] = float(np.mean(proj_plane_pixel_scales(w)) * 3600.0)
    except Exception:
        pass
    return info


def compute_live_detector_preview(
    cfg: Mapping[str, Any],
    header_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute live effective GAIN, DAOPHOT RE (ADU), and SATURATE matching stage5_daophot.py."""
    from photpipe.config import load_instrument_preset, resolve_detector_params
    from photpipe.photometry import compute_effective_detector_params

    hinfo = header_info or {}
    hdr = hinfo.get("header")
    inst_blk = cfg.get("instrument") or {}
    inst_cfg: dict[str, Any] = {}
    if inst_blk.get("preset"):
        try:
            inst_cfg = load_instrument_preset(str(inst_blk["preset"]), readout_mode=inst_blk.get("readout_mode"))
        except Exception:
            inst_cfg = {}

    base = resolve_detector_params(cfg, inst_cfg, header=hdr)
    raw_gain = float(base["gain"])
    raw_rn = float(base["rdnoise"])
    gain_src = str(base["gain_source"])
    rn_src = str(base["rdnoise_source"])
    sat_val = float(base["saturation"])
    sat_src = str(base.get("saturation_source", "config"))

    mode = str(inst_blk.get("detector_params_mode", "auto")).strip().lower()
    phot = cfg.get("photometry") or {}
    hdr_has_stage3_eff = hdr is not None and "NCOMBINE" in hdr and "COMBINE" in hdr
    n_comb = hinfo.get("n_combine_hdr")
    comb_mode = str(hinfo.get("combine_hdr") or "average")
    if n_comb is None:
        if mode in ("fits_header", "header", "fits", "auto"):
            n_comb, comb_mode = 1, "single"
        else:
            f_avg = max(1, int(phot.get("frames_avg", 1) or 1))
            f_sum = max(1, int(phot.get("frames_sum", 1) or 1))
            if f_sum > 1 and f_avg == 1:
                n_comb, comb_mode = f_sum, "sum"
            else:
                n_comb, comb_mode = f_avg, "average"

    from_hdr = gain_src.startswith("fits_header") and rn_src.startswith("fits_header")
    already_eff = (from_hdr and hdr_has_stage3_eff) or (from_hdr and mode in ("fits_header", "header", "fits") and n_comb == 1)

    if phot.get("n_combine_override") is not None:
        n_comb = max(1, int(phot["n_combine_override"]))
        comb_mode = "single" if n_comb == 1 else "average"
        already_eff = False if n_comb > 1 else already_eff
    if phot.get("gain_override") is not None:
        raw_gain = float(phot["gain_override"])
        gain_src = "manual_override"
        already_eff = False
    if phot.get("rdnoise_override") is not None:
        raw_rn = float(phot["rdnoise_override"])
        rn_src = "manual_override"
        already_eff = False
    if phot.get("saturate_override") is not None:
        sat_val = float(phot["saturate_override"])
        sat_src = "manual_override"

    scaled = compute_effective_detector_params(
        gain=raw_gain,
        rdnoise=raw_rn,
        n_combine=int(n_comb),
        combine=comb_mode,
        header_already_effective=already_eff,
    )
    re_adu = (scaled["eff_rdnoise"] / scaled["raw_gain"]) if scaled["raw_gain"] > 0 else scaled["eff_rdnoise"]
    return {
        "n_combine": int(scaled["n_combine"]),
        "combine": str(scaled["combine"]),
        "raw_gain": float(scaled["raw_gain"]),
        "raw_rn": float(scaled["raw_rdnoise"]),
        "eff_gain": float(scaled["eff_gain"]),
        "eff_rn": float(scaled["eff_rdnoise"]),
        "re_adu": float(re_adu),
        "saturate": float(sat_val),
        "gain_source": gain_src,
        "rn_source": rn_src,
        "sat_source": sat_src,
        "exptime": hinfo.get("exptime"),
        "filter": hinfo.get("filter"),
        "pixel_scale_arcsec": hinfo.get("pixel_scale_arcsec"),
    }


def _review_run_config_headless(
    cfg: dict[str, Any],
    band: str,
    phase: str,
    resolved_image: Path | None,
    cfg_path: Path | None,
    header_info: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    import copy
    import shlex
    import shutil
    import subprocess
    import tempfile
    import yaml
    from photpipe.config import get_param_doc

    working = copy.deepcopy(cfg)
    tabs = _PREPHOT_TABS if phase == "prephotometry" else _PHOT_TABS
    det = compute_live_detector_preview(working, header_info)

    print(f"\n=== Pre-Flight Config Review [{phase}] | Target={working.get('target', {}).get('name')} | Band={band} ===")
    if header_info.get("fits_path"):
        print(f"  FITS: {header_info['fits_path']}")
    print(
        f"  Detector: N_eff={det['n_combine']} ({det['combine']}) | "
        f"Effective GAIN={det['eff_gain']:.3f} e-/ADU ({det['gain_source']}) | "
        f"DAOPHOT RE={det['re_adu']:.3f} ADU ({det['rn_source']}) | "
        f"SATURATE={det['saturate']:.1f} ADU ({det['sat_source']})"
    )
    for tab_name, keys in tabs:
        print(f"  [{tab_name}]")
        for k in keys:
            val = _get_dotted_value(working, k)
            doc = get_param_doc(k)
            print(f"    {k} = {val!r}  # {doc['description']}")

    try:
        ans = input("  Proceed? [Y] Start / [e] Edit in $EDITOR / [n] Cancel [Y]: ").strip().lower()
    except EOFError:
        ans = "y"

    if ans in ("n", "no", "q", "cancel"):
        return "cancel", working

    if ans in ("e", "edit"):
        editor_raw = os.environ.get("EDITOR") or os.environ.get("VISUAL") or shutil.which("nano") or shutil.which("vi") or "vi"
        ed_cmd = shlex.split(editor_raw)
        tmp_f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
        try:
            tmp_f.write(yaml.safe_dump(working, sort_keys=False))
            tmp_f.close()
            subprocess.run(ed_cmd + [tmp_f.name], check=True)
            edited = yaml.safe_load(Path(tmp_f.name).read_text(encoding="utf-8"))
            if isinstance(edited, dict):
                working = edited
        except Exception as exc:
            print(f"  [WARNING] Editor reload failed ({exc}); keeping previous config.")
        finally:
            try:
                Path(tmp_f.name).unlink(missing_ok=True)
            except Exception:
                pass
        return "save_and_run", working

    return "save_and_run", working


def review_run_config_gui(
    cfg: dict[str, Any],
    band: str,
    phase: str,
    resolved_image: Path | None = None,
    cfg_path: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Pre-Flight Config & FITS Header Inspector GUI (semi-auto mode).

    Returns `(action, updated_cfg)` where `action` is `'save_and_run'`,
    `'run_once'`, or `'cancel'`.
    """
    import copy
    from photpipe.config import (
        flatten_config_keys,
        format_param_tooltip,
        get_param_doc,
        set_dotted_config_key,
    )

    working = copy.deepcopy(cfg)
    header_info = _inspect_fits_header_for_gui(working, band=band, phase=phase, resolved_image=resolved_image)

    if not _has_display():
        return _review_run_config_headless(working, band, phase, resolved_image, cfg_path, header_info)

    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog, ttk
    except Exception:
        return _review_run_config_headless(working, band, phase, resolved_image, cfg_path, header_info)

    try:
        root = tk.Tk()
    except Exception:
        return _review_run_config_headless(working, band, phase, resolved_image, cfg_path, header_info)

    phase_title = "Pre-Photometry (Stages 1-4)" if phase == "prephotometry" else "Photometry (Stage 5)"
    tgt_name = str((working.get("target") or {}).get("name") or "Target")
    root.title(f"photpipe Pre-Flight Inspector — {phase_title} [{tgt_name} / {band}]")
    root.geometry("980x720")
    root.minsize(760, 540)

    action_holder: dict[str, str] = {"action": "cancel"}
    var_map: dict[str, tuple[Any, Any]] = {}
    all_keys_tree: Any = None
    refresh_tree_fn: list[Callable[[], None]] = []

    # Top Banner
    banner = ttk.Frame(root, padding=(10, 8))
    banner.pack(fill="x")
    fits_lbl = header_info.get("fits_path") or "(not yet generated / raw_dir scan)"
    px_s = f"{header_info['pixel_scale_arcsec']:.3f}\"/px" if header_info.get("pixel_scale_arcsec") else "n/a"
    exp_s = f"{header_info['exptime']:.1f}s" if header_info.get("exptime") is not None else "n/a"
    ttk.Label(
        banner,
        text=f"Phase: {phase_title}   |   Target: {tgt_name}   |   Filter: {band}   |   Scale: {px_s}   |   EXPTIME: {exp_s}",
        font=("TkDefaultFont", 10, "bold"),
    ).pack(anchor="w")
    ttk.Label(banner, text=f"Resolved FITS: {fits_lbl}").pack(anchor="w")

    det_bar_var = tk.StringVar()
    ttk.Label(banner, textvariable=det_bar_var, foreground="#0a5a8a", font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(3, 0))

    # Parameter Description Status Bar (bottom-above-buttons)
    status_var = tk.StringVar(value="Hover or focus any parameter to inspect its units, default, and documentation.")

    def _set_status(text: str) -> None:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 3:
            status_var.set(f"{lines[0]}  |  {lines[1]}\n{lines[2]}")
        elif lines:
            status_var.set("\n".join(lines[:2]))

    def _sync_vars_to_cfg(strict: bool = False) -> None:
        # Sync trim_mode first so preproc.trim serializer sees the active mode
        if "preproc.trim_mode" in var_map:
            tm_var, tm_orig = var_map["preproc.trim_mode"]
            set_dotted_config_key(working, "preproc.trim_mode", _parse_widget_value(str(tm_var.get()), tm_orig, key="preproc.trim_mode"))
        for k, (tk_var, orig_val) in var_map.items():
            if k == "preproc.trim_mode":
                continue
            if k == "preproc.trim" and isinstance(tk_var, dict):
                cur_tm = str(_get_dotted_value(working, "preproc.trim_mode", "auto") or "auto")
                box_raw = {side: sv.get() for side, sv in tk_var.items()}
                try:
                    val_trim = parse_trim_box_values(box_raw, orig_val=orig_val, trim_mode=cur_tm)
                except ValueError:
                    if strict:
                        raise
                    continue
                set_dotted_config_key(working, k, val_trim)
            elif isinstance(tk_var, tk.BooleanVar):
                set_dotted_config_key(working, k, bool(tk_var.get()))
            else:
                set_dotted_config_key(working, k, _parse_widget_value(str(tk_var.get()), orig_val, key=k))

    def _update_det_bar(*_args: Any) -> None:
        _sync_vars_to_cfg()
        d = compute_live_detector_preview(working, header_info)
        det_bar_var.set(
            f"N_eff={d['n_combine']} ({d['combine']})  |  "
            f"Effective GAIN: {d['eff_gain']:.3f} e-/ADU ({d['gain_source']})  |  "
            f"DAOPHOT RE: {d['re_adu']:.3f} ADU ({d['rn_source']})  |  "
            f"SATURATE: {d['saturate']:.1f} ADU ({d['sat_source']})"
        )

    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=10, pady=(2, 4))

    tabs = _PREPHOT_TABS if phase == "prephotometry" else _PHOT_TABS
    for tab_title, keys in tabs:
        outer = ttk.Frame(notebook)
        notebook.add(outer, text=tab_title)
        canvas = tk.Canvas(outer, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas, padding=10)
        inner.bind("<Configure>", lambda _e, c=canvas: c.configure(scrollregion=c.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        for row_idx, key in enumerate(keys):
            cur_val = _get_dotted_value(working, key)
            doc = get_param_doc(key)
            tip_text = format_param_tooltip(key)

            lbl_text = doc["label"] + (f" ({doc['units']})" if doc.get("units") else "")
            lbl = ttk.Label(inner, text=lbl_text, width=30, anchor="w")
            lbl.grid(row=row_idx, column=0, sticky="w", padx=(2, 8), pady=3)
            HoverToolTip(lbl, tip_text, on_hover=_set_status)

            if key == "preproc.trim":
                init_boxes = trim_dict_to_box_values(cur_val)
                box_frame = ttk.Frame(inner)
                box_vars: dict[str, Any] = {}
                HoverToolTip(box_frame, tip_text, on_hover=_set_status)
                for side_lbl, side_key in (("Top", "top"), ("Right", "right"), ("Bottom", "bottom"), ("Left", "left")):
                    slbl = ttk.Label(box_frame, text=f"{side_lbl}:")
                    slbl.pack(side="left", padx=(0, 3))
                    HoverToolTip(slbl, tip_text, on_hover=_set_status)
                    sv = tk.StringVar(value=init_boxes[side_key])
                    sv.trace_add("write", _update_det_bar)
                    ent = ttk.Entry(box_frame, textvariable=sv, width=6)
                    ent.pack(side="left", padx=(0, 10))
                    ent.bind("<FocusIn>", lambda _e, t=tip_text: _set_status(t), add="+")
                    HoverToolTip(ent, tip_text, on_hover=_set_status)
                    box_vars[side_key] = sv
                var_map[key] = (box_vars, cur_val)
                box_frame.grid(row=row_idx, column=1, sticky="w", padx=(0, 6), pady=3)
            else:
                if isinstance(cur_val, bool):
                    v: Any = tk.BooleanVar(value=cur_val)
                    widget: Any = ttk.Checkbutton(inner, variable=v, text=key)
                elif key in _CHOICE_OPTIONS:
                    v = tk.StringVar(value="" if cur_val is None else str(cur_val))
                    widget = ttk.Combobox(inner, textvariable=v, values=list(_CHOICE_OPTIONS[key]), width=38)
                else:
                    v = tk.StringVar(value="" if cur_val is None else str(cur_val))
                    widget = ttk.Entry(inner, textvariable=v, width=40)

                var_map[key] = (v, cur_val)
                v.trace_add("write", _update_det_bar)
                widget.grid(row=row_idx, column=1, sticky="ew", padx=(0, 6), pady=3)
                widget.bind("<FocusIn>", lambda _e, t=tip_text: _set_status(t), add="+")
                HoverToolTip(widget, tip_text, on_hover=_set_status)

                if key in ("photometry.input_image", "autophot.template", "plate_solve.astrometry_ref_image"):
                    def _browse(tk_v: Any = v, k_name: str = key) -> None:
                        p = filedialog.askopenfilename(title=f"Select {k_name}")
                        if p:
                            tk_v.set(p)
                    btn = ttk.Button(inner, text="Browse...", command=_browse, width=10)
                    btn.grid(row=row_idx, column=2, sticky="w", pady=3)

        inner.columnconfigure(1, weight=1)

    # Searchable All Config Keys Tab
    all_tab = ttk.Frame(notebook, padding=8)
    notebook.add(all_tab, text="All Config Keys")
    search_row = ttk.Frame(all_tab)
    search_row.pack(fill="x", pady=(0, 6))
    ttk.Label(search_row, text="Filter keys:").pack(side="left", padx=(0, 6))
    search_var = tk.StringVar()
    search_entry = ttk.Entry(search_row, textvariable=search_var)
    search_entry.pack(side="left", fill="x", expand=True)

    tree_frame = ttk.Frame(all_tab)
    tree_frame.pack(fill="both", expand=True)
    all_keys_tree = ttk.Treeview(tree_frame, columns=("key", "value", "default", "desc"), show="headings")
    for col, heading, width in (
        ("key", "Key", 240),
        ("value", "Current Value", 170),
        ("default", "Default", 140),
        ("desc", "Description", 360),
    ):
        all_keys_tree.heading(col, text=heading)
        all_keys_tree.column(col, width=width, anchor="w")
    tv_vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=all_keys_tree.yview)
    all_keys_tree.configure(yscrollcommand=tv_vsb.set)
    all_keys_tree.pack(side="left", fill="both", expand=True)
    tv_vsb.pack(side="right", fill="y")

    def _populate_tree(*_args: Any) -> None:
        _sync_vars_to_cfg()
        q = search_var.get().strip().lower()
        for iid in all_keys_tree.get_children():
            all_keys_tree.delete(iid)
        for dk, val in flatten_config_keys(working):
            doc = get_param_doc(dk)
            if q and q not in dk.lower() and q not in doc["description"].lower():
                continue
            all_keys_tree.insert("", "end", iid=dk, values=(dk, repr(val), repr(doc.get("default")), doc["description"]))

    refresh_tree_fn.append(_populate_tree)
    search_var.trace_add("write", _populate_tree)
    TreeviewHoverToolTip(all_keys_tree, lambda item_id: format_param_tooltip(item_id), on_hover=_set_status)

    def _edit_tree_row(_event: Any = None) -> None:
        sel = all_keys_tree.selection()
        if not sel:
            return
        dk = sel[0]
        cur_v = _get_dotted_value(working, dk)
        new_s = simpledialog.askstring(f"Edit {dk}", format_param_tooltip(dk) + "\n\nNew value:", initialvalue="" if cur_v is None else str(cur_v), parent=root)
        if new_s is None:
            return
        parsed = _parse_widget_value(new_s, cur_v, key=dk)
        set_dotted_config_key(working, dk, parsed)
        if dk in var_map:
            tk_v, _ = var_map[dk]
            if dk == "preproc.trim" and isinstance(tk_v, dict):
                bvals = trim_dict_to_box_values(parsed)
                for side_k, sv in tk_v.items():
                    sv.set(bvals[side_k])
            elif isinstance(tk_v, tk.BooleanVar):
                tk_v.set(bool(parsed))
            else:
                tk_v.set("" if parsed is None else str(parsed))
        _populate_tree()
        _update_det_bar()

    all_keys_tree.bind("<Double-1>", _edit_tree_row)
    _populate_tree()
    _update_det_bar()

    # Status Bar + Action Buttons
    status_frame = ttk.LabelFrame(root, text="Parameter Info", padding=(8, 4))
    status_frame.pack(fill="x", padx=10, pady=(2, 4))
    ttk.Label(status_frame, textvariable=status_var, justify="left", wraplength=920).pack(anchor="w")

    btn_bar = ttk.Frame(root, padding=(10, 6))
    btn_bar.pack(fill="x")

    def _finish(act: str) -> None:
        if act != "cancel":
            try:
                _sync_vars_to_cfg(strict=True)
            except ValueError as exc:
                messagebox.showerror("Invalid Configuration", str(exc), parent=root)
                return
        action_holder["action"] = act
        root.destroy()

    ttk.Button(btn_bar, text="Save & Start Run", command=lambda: _finish("save_and_run")).pack(side="right", padx=4)
    ttk.Button(btn_bar, text="Run Once (Don't Save YAML)", command=lambda: _finish("run_once")).pack(side="right", padx=4)
    ttk.Button(btn_bar, text="Cancel Run", command=lambda: _finish("cancel")).pack(side="right", padx=4)

    root.bind("<Return>", lambda _e: _finish("save_and_run"))
    root.bind("<Escape>", lambda _e: _finish("cancel"))
    root.protocol("WM_DELETE_WINDOW", lambda: _finish("cancel"))
    root.mainloop()

    return action_holder["action"], working
