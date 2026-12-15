import numpy as np

from polyzero.config import load_config
from polyzero.model.canvas import canvas_views
from polyzero.render import camera_rig

CFG = load_config()


def test_the_canvas_is_the_stop_c_setting_with_a_fixed_view_list():
    c = CFG["model"]["canvas"]
    assert (c["res"], c["grid"], c["view_masks"]) == (64, 4, False)
    v = canvas_views(CFG, np.zeros(3), 1.0)
    assert [x["name"] for x in v] == ["front", "left", "top", "game"]
    backs = np.array([x["back"] for x in v])
    assert np.linalg.matrix_rank(backs) == 3  # front, left, top see along three axes
    rig = camera_rig(CFG, np.zeros(3), 1.0)
    game = next(x for x in rig if x["name"] == "game")
    assert np.allclose(v[3]["back"], game["back"]) and v[3]["half"] == game["half"]
    assert not all(np.allclose(a["back"], b["back"]) for a, b in zip(v, rig[:4]))  # not rig[:4]
