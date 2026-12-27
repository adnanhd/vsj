# Saved models of the TSP and MNIST matching tables

`numbers.tsv` lists the printed numbers of Tables 3, 4, 11, 17, 20, 23, 24 and 25 that come from the paper's TSP and
matching runs, and `recorded.tsv` holds the regret and the share of optimal decisions that each of these runs logged.
`python make_table.py` prints every number from `recorded.tsv` beside the paper's; all are equal. The runs were made
with an earlier code base; `tsp/run_rows.py` and `matching/run_rows.py` train the same settings with the code of this
repository.

| Column | Content |
|---|---|
| `table`, `column`, `row` | place of the number in the paper |
| `printed` | the printed value |
| `problem`, `split` | `tsp` or `matching`; `test` or `val` |
| `kind` | mean and sample standard deviation, of the rounded regrets (`mean of rounded`), a difference of two means, or a count of runs (Table 17) |
| `models` | the model files, one per seed; a run without a file in the archive is named by its folder |

A model file is named by the first 12 digits of its sha256. Unpack the archive of the models into `MODELS`, then score
them in the environments of `tsp/` and `matching/`:

```bash
for split in test val; do
  python list_models.py tsp $split | (cd $MODELS && xargs python $REPO/tsp/evaluate.py --data $TSP_DATA --split $split) > tsp-$split.tsv
  python list_models.py matching $split | (cd $MODELS && xargs python $REPO/matching/evaluate.py --data $MATCHING_DATA --split $split) > matching-$split.tsv
done
python make_table.py --test tsp-test.tsv matching-test.tsv --val tsp-val.tsv matching-val.tsv
```

With these files `make_table.py` prints each number beside the one its models give, and whether the two are equal. The scores depend on the
CPU: on ours the matching numbers differ from the paper by at most 0.0002 and the TSP numbers by at most 0.0105.
`tsp/README.md` measures how far the instruction set alone moves a TSP model's regret.
