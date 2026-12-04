"""Stable cluster IDs: re-clustering must not renumber alerts. No warehouse needed."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.detection.cluster import stable_ids  # noqa: E402

L = "FORD__EXPLORER"


def members(spec: dict[str, range]) -> pd.DataFrame:
    return pd.DataFrame([{"odino": o, "cluster_id": cid} for cid, rng in spec.items() for o in rng])


def test_same_clusters_with_new_numbers_keep_their_old_ids():
    old = members({f"{L}__000": range(0, 50), f"{L}__001": range(50, 80)})
    # HDBSCAN swapped the numbers and each cluster gained a few new complaints
    new = members({f"{L}__000": range(50, 85), f"{L}__001": range(0, 55)})
    assert stable_ids(new, old) == {f"{L}__000": f"{L}__001", f"{L}__001": f"{L}__000"}


def test_new_cluster_gets_a_number_never_used_before():
    old = members({f"{L}__000": range(0, 50), f"{L}__007": range(50, 80)})
    new = members({f"{L}__000": range(0, 50), f"{L}__001": range(200, 230)})
    m = stable_ids(new, old, reserved={f"{L}__009"})            # 009 has a brief from an earlier run
    assert m[f"{L}__000"] == f"{L}__000"
    assert m[f"{L}__001"] == f"{L}__010"                        # above 007 and the reserved 009


def test_split_cluster_bigger_part_keeps_the_id():
    old = members({f"{L}__000": range(0, 100)})
    new = members({f"{L}__000": range(0, 30), f"{L}__001": range(30, 100)})
    m = stable_ids(new, old)
    assert m[f"{L}__001"] == f"{L}__000"                        # 70 shared complaints beat 30
    assert m[f"{L}__000"] == f"{L}__001"                        # the smaller part is a new cluster


def test_small_overlap_is_not_enough():
    old = members({f"{L}__000": range(0, 100)})
    new = members({f"{L}__000": list(range(0, 10)) + list(range(500, 600))})
    assert stable_ids(new, old)[f"{L}__000"] == f"{L}__001"     # 10 of 100 shared: a different failure


def test_ids_never_cross_vehicle_lines_and_first_run_keeps_numbers():
    old = members({"KIA__SOUL__000": range(0, 40)})
    new = members({f"{L}__000": range(0, 40)})                  # (not realistic, but must not match)
    assert stable_ids(new, old) == {f"{L}__000": f"{L}__000"}
    assert stable_ids(new, pd.DataFrame()) == {f"{L}__000": f"{L}__000"}


def test_mapping_is_one_to_one():
    old = members({f"{L}__000": range(0, 60), f"{L}__001": range(60, 120)})
    new = members({f"{L}__000": range(0, 60), f"{L}__001": range(0, 60), f"{L}__002": range(60, 120)})
    m = stable_ids(new, old)
    assert len(set(m.values())) == len(m)
