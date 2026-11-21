# MIR-ST500-style label release

This directory publishes the final label-only training set produced by the
madmom + RMVPE alignment pipeline.

- Selection: `match_rate >= 0.90` and `num_notes_total > 10`
- Total: 6,924 songs
- Split: ranks 1-1,384 form the top-20% holdout pool; seed `20260718`
  assignment divides it into validation 692 and test 692; ranks 1,385-6,924
  form train 5,540.
- Labels: `{key: [[onset_sec, offset_sec, midi], ...]}`
- Audio is not included.

Files:

- `labels.json`: aligned note labels.
- `splits/train.txt`, `val.txt`, `test.txt`: audio/label keys.
- `splits/*_ids.txt`: Hooktheory IDs.
- `manifest.csv`: public quality, alignment, and cleanup metadata.
- `stats.json`: selection, split, and label audit.
- `release_manifest.json`: file sizes and SHA-256 checksums.

See the repository-level `END_TO_END.md` for full provenance and reproduction.
