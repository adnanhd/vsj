# Training cost: Table 21

Per training batch on the CPU, the forward and backward pass of the decision layer, the complete step and the peak
memory of each native backward rule and its VSJ counterpart, on the training pipelines of this repository.

**Setup.** No new packages: each benchmark runs in the environment of its own folder (`knapsack/.venv`, `pear/.venv`,
`tsp/.venv`, `matching/.venv`, see the top README); `--python knapsack=PATH` points to another one. Linux only (the peak
memory is read from `/proc`). The TSP and MNIST matching data are those of `tsp/README.md` and `matching/README.md`;
the binary knapsack data are generated on first use into `runs/data/pear`.

**Run.**

```bash
cd runtime
python run_cells.py --tsp-data $TSP_DATA --matching-data $MATCHING_DATA   # every cell, seeds 0-2
python make_table.py                                                     # measured next to the paper's values
python make_table.py --phases                                            # the parts of the complete step
```

`--cells knapsack-spo pear` runs a subset (names in `cells.json`); `--seeds 0 --warmup 1 --batches 3` is a short check
of a few minutes; `-n` prints the commands without running them. Finished cells are skipped. One cell writes
`runs/<cell>/<arm>/seed<s>/` (`batches.csv` per batch, `summary.csv`, `probe.log`); `runs/timing.csv` collects the
summaries.

**Protocol.** One cell at a time on one CPU host, every process on one thread (OpenMP, MKL, OpenBLAS and torch, diffcp's
batch solves, Gurobi, one solver worker), native and VSJ back to back, their order alternating with the seed. OSQP
runs its built-in linear algebra (`OSQP_ALGEBRA_BACKEND=builtin`): osqp 1.1 otherwise tries to import its optional CUDA
and MKL backends at every solver it builds, which on a network or FUSE file system adds about 2 ms to each of the 128
OSQP solves of a batch and changes no iterate. Each of
the seeds 0-2 runs 5 warm-up batches and then 40 timed batches; the table reports mean +- sample std over the seeds.
Native and VSJ of a seed train on the same batches: `batches.csv` holds a CRC32 of every batch's input, and
`make_table.py` counts the seeds on which the two arms agree.

`probe.py` wraps the pipeline's own training loop (`knapsack/Knapsack/testknapsack.py`, PEAR's training entry point as
`pear/benchmarks/pear/clean_worker.py` calls it, `tsp/train.py`, `matching/train.py`) without changing it:

- forward: the decision layer's forward pass;
- backward: from the start of backward until the gradient of the predicted costs is complete, plus any backward the
  training step runs itself; for VSJ it includes certificate acquisition and the correction;
- complete step: from the start of the predictor's forward pass to the end of the optimizer update;
- peak memory: the peak resident set size of the process during the step.

**Configurations.** `cells.json` names, for each row of Table 21, the row of `knapsack/knapsack_rows.json`,
`tsp/tsp_rows.json` or `matching/matching_rows.json`, or the arm of `pear/configs/knapsack/`, that each arm trains,
and the values printed in the paper. Three knapsack configurations differ from their table row in a setting that the
timed runs used: the SparseMAP native (row B2) at learning rate 1, and both Log-barrier arms (rows B5 and L14) at
mu = 10, the VSJ arm at learning rate 1. The SPO+ composition on MNIST matching (row 9) uses the fixed metric M = 10 I,
as the timed run did. The Panel A rows of MNIST matching are rows B1-B5 (native) and R1-R5 (matched VSJ) of
`matching/matching_rows.json`; the SparseMAP native needs LP-SparseMAP, built as `matching/README.md` describes.

**Timings depend on the machine.** The paper's values were measured on one shared CPU server; another machine, another
load or other library builds give other absolute values; the ratio of VSJ to native is the quantity to compare. The
TSP and MNIST matching rows of the paper were timed on an earlier implementation of these two pipelines, which held
more data in memory; the peak memory of `tsp/` and `matching/` is lower. The full run of the paper's cells took about
75 minutes on that server.
