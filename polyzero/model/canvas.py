"""The brain's canvas views (step-7 review change 1): a fixed list from config model.canvas.views, D32 level views
(target/views.py SIDES) and the game camera (render.game_camera), framed like the rig. Any other count or grid needs a
new spike and a STOP C regression first."""
from ..render.rig import _view
from ..target.views import SIDES


def canvas_views(cfg, centre, radius):
    c = cfg["model"]["canvas"]
    half = max(radius, 1e-6) * cfg["render"]["frame_margin"]
    g = cfg["render"]["game_camera"]
    out = []
    for name in c["views"]:
        if name == "game":
            out.append(_view("game", g["azimuth_deg"], g["elevation_deg"], centre, half))
        elif name in SIDES:
            out.append(_view(name, *SIDES[name], centre, half))
        else:
            raise ValueError(f"unknown canvas view {name!r}")
    return out
