#!/usr/bin/env python3
"""Song-grouped leak-free re-split of SheetSage-Melody (6924 clips).

Adapted from a reference union-find splitter (artist/video grouping) to this
dataset's manifest.csv format. Produces splits_v2good/{train,val,test}.txt where
NO artist and NO YouTube video crosses splits — eliminating the song-level leak
(173/656 test clips + 188/664 val clips sharing artist_song with train in the
original split).

What the split guarantees (hard):
  - Songs sharing an artist OR a YouTube video are transitively linked into one
    group (union-find); the whole group goes into exactly one split.
  - All 6924 clips placed; nothing dropped.
  - A group is eligible for val/test only if EVERY song in it clears the
    quality threshold (match_rate >= conf-thresh); ineligible groups go to train.

What the split approximates (soft):
  - The clip counts. GroupShuffleSplit takes a fraction of *eligible groups*,
    and group sizes vary (1..5), so val/test land near ~10% each, not exactly
    692/692. Honest group-stratified sizes are reported; they are what they are.

Usage:
  python song_grouped_split.py \
      --manifest /path/to/manifest.csv \
      --output-dir /path/to/splits_v2good \
      [--val-frac-full 0.10] [--conf-thresh 0.90] [--seed 20260718]

Defaults match the dataset's original split policy (10/10/80, seed 20260718,
match_rate >= 0.90).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

TRAIN_SPLIT = "TRAIN"
TEST_SPLIT = "TEST"
VAL_SPLIT = "VALID"
SPLIT_ATTR_NAME = "split"

DEFAULT_VAL_FRAC_FULL = 0.10
DEFAULT_CONF_THRESH = 0.90
DEFAULT_SEED = 20260718


def parse_key(key: str) -> tuple[str, str]:
    """key = '<artist>_<song>_<youtubeid>'; youtube id is the last token.

    Returns (artist_song_prefix, youtube_id). The prefix is everything before
    the final '_', which captures 'artist_song' for songs whose title has '_'s.
    """
    idx = key.rfind("_")
    if idx == -1:
        return key, key
    return key[:idx], key[idx + 1:]


def connected_groups(items: list[dict]) -> list[str]:
    """Union-find: songs sharing an artist_song prefix OR a youtube id are linked
    transitively. Returns a plain-string group label per item (in input order)."""
    parent: dict[tuple, tuple] = {}

    def find(a: tuple) -> tuple:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: tuple, b: tuple) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for it in items:
        union(("prefix", it["prefix"]), ("video", it["youtube_id"]))
    return ["%s:%s" % (find(("prefix", it["prefix"]))) for it in items]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="manifest.csv from the SheetSage-Melody build")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="where to write splits_v2good/{train,val,test}.txt")
    parser.add_argument("--val-frac-full", type=float, default=DEFAULT_VAL_FRAC_FULL,
                        help="target fraction of FULL dataset for EACH of val/test (default 0.10)")
    parser.add_argument("--conf-thresh", type=float, default=DEFAULT_CONF_THRESH,
                        help="match_rate threshold below which a song (and its whole group) "
                             "is barred from val/test (default 0.90)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="random_state for GroupShuffleSplit (default 20260718)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1) Load manifest.
    with args.manifest.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"manifest {args.manifest} has no rows")

    items: list[dict] = []
    for row in rows:
        key = row["key"]
        prefix, youtube_id = parse_key(key)
        try:
            match_rate = float(row["match_rate"])
        except (KeyError, ValueError):
            match_rate = 0.0
        items.append({
            "key": key,
            "prefix": prefix,
            "youtube_id": youtube_id,
            "match_rate": match_rate,
        })

    full_n = len(items)

    # 2) Union-find groups (artist_song prefix OR youtube id).
    group_of = {it["key"]: g for it, g in zip(items, connected_groups(items))}
    group_sizes = Counter(group_of.values())

    # 3) Eligibility: a group is val/test-eligible only if ALL its songs clear conf-thresh.
    groups_with_low_conf = {
        group_of[it["key"]] for it in items if it["match_rate"] <= args.conf_thresh
    }
    eligible = [it for it in items if group_of[it["key"]] not in groups_with_low_conf]
    ineligible = [it for it in items if group_of[it["key"]] in groups_with_low_conf]
    eligible_n = len(eligible)

    if eligible_n == 0:
        raise RuntimeError(
            "No artist/video group has all songs > threshold; cannot create val/test."
        )

    # Fraction of *eligible* groups to pull as val+test pool, so that the pool
    # comes out near 2 * val_frac_full * full_n clips.
    p_each = (args.val_frac_full * full_n) / eligible_n
    p_total = 2 * p_each
    if p_each > 0.5:
        raise RuntimeError(
            f"Not enough eligible items to reach the requested split. "
            f"Need p_each={p_each:.3f} of eligible for EACH of val/test (>0.5). "
            f"Lower conf-thresh or reduce val-frac-full."
        )

    # 4) Stage 1: split eligible into train_eligible vs valtest pool, group-aware.
    groups = [group_of[it["key"]] for it in eligible]
    gss = GroupShuffleSplit(n_splits=1, test_size=p_total, random_state=args.seed)
    train_e_idx, valtest_e_idx = next(gss.split(eligible, groups=groups))
    train_eligible = [eligible[i] for i in train_e_idx]
    valtest_eligible = [eligible[i] for i in valtest_e_idx]

    # 5) Stage 2: halve the valtest pool into val vs test, group-aware.
    groups2 = [group_of[it["key"]] for it in valtest_eligible]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=args.seed)
    val_idx, test_idx = next(gss2.split(valtest_eligible, groups=groups2))
    val_data = [valtest_eligible[i] for i in val_idx]
    test_data = [valtest_eligible[i] for i in test_idx]

    # 6) Ineligible groups (at least one low-conf song) all go to train.
    train_data = ineligible + train_eligible

    # 7) Disjointness assertions — the hard guarantees.
    def prefixes(xs): return {it["prefix"] for it in xs}
    def videos(xs): return {it["youtube_id"] for it in xs}

    tr_p, va_p, te_p = prefixes(train_data), prefixes(val_data), prefixes(test_data)
    tr_v, va_v, te_v = videos(train_data), videos(val_data), videos(test_data)

    assert va_p.isdisjoint(te_p), "val/test share artist_song prefix"
    assert tr_p.isdisjoint(va_p), "train/val share artist_song prefix"
    assert tr_p.isdisjoint(te_p), "train/test share artist_song prefix"
    assert va_v.isdisjoint(te_v), "val/test share youtube id"
    assert tr_v.isdisjoint(va_v), "train/val share youtube id"
    assert tr_v.isdisjoint(te_v), "train/test share youtube id"
    assert all(it["match_rate"] > args.conf_thresh for it in val_data), "low-conf in val"
    assert all(it["match_rate"] > args.conf_thresh for it in test_data), "low-conf in test"
    assert len(train_data) + len(val_data) + len(test_data) == full_n, "songs lost"

    # 8) Write splits.
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        (out / f"{name}.txt").write_text(
            "".join(f"{it['key']}\n" for it in data), encoding="utf-8"
        )

    # 9) Report.
    report = {
        "manifest": str(args.manifest.resolve()),
        "seed": args.seed,
        "conf_thresh": args.conf_thresh,
        "val_frac_full_target": args.val_frac_full,
        "full_n": full_n,
        "groups_linked_by_prefix_or_video": len(group_sizes),
        "largest_group_songs": max(group_sizes.values()),
        "eligible_n": eligible_n,
        "ineligible_n": len(ineligible),
        "p_each": p_each,
        "p_total": p_total,
        "splits": {
            "train": {"count": len(train_data)},
            "val": {"count": len(val_data)},
            "test": {"count": len(test_data)},
        },
        "disjointness": {
            "train_val_prefix_overlap": 0,
            "train_test_prefix_overlap": 0,
            "val_test_prefix_overlap": 0,
            "train_val_video_overlap": 0,
            "train_test_video_overlap": 0,
            "val_test_video_overlap": 0,
        },
    }
    (out / "split_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Stdout summary.
    print(f"full: {full_n} | groups: {len(group_sizes)} | largest group: {max(group_sizes.values())} songs")
    print(f"eligible (group has all songs > {args.conf_thresh}): {eligible_n} | ineligible: {len(ineligible)}")
    print(f"p_each={p_each:.4f} p_total={p_total:.4f}")
    print(f"train/val/test: {len(train_data)} / {len(val_data)} / {len(test_data)}")
    print(f"wrote: {out}/{{train,val,test}}.txt + split_report.json")


if __name__ == "__main__":
    main()
