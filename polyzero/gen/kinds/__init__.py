"""Pilot kinds (M2 step 4). Each module: KIND, FAMILY, BUDGETS, TAGS, sample(rng, budget, preset) -> Program."""
from . import fence_section, pine_tree, rocket, treasure_chest

KINDS = {m.KIND: m for m in (treasure_chest, fence_section, pine_tree, rocket)}
