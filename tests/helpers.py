from visionflow.datalab.duplicates import find_duplicates
from visionflow.datalab.loader import load_dataset
from visionflow.models import run_bakeoff

NAMES = ("ok", "scratch", "rust")


def bakeoff_for(root, out, seed=0):
    recs = load_dataset(root)
    exact, near, _, _ = find_duplicates(recs)
    return recs, run_bakeoff(recs, [g.members for g in exact + near], root, out, seed=seed)
