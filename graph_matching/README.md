# Pascal VOC-U graph matching: Table 15

BB-GM ([Rolinek et al., ECCV 2020](https://arxiv.org/abs/2003.11657)) matches the keypoints of two images of one class:
VGG16 features at the keypoints, two SplineConv layers on each Delaunay graph, unary and pairwise costs from learned
affinities, and LPMP's quadratic assignment solver as the forward. Keypoints present in one image only stay unmatched
(Pascal VOC-U). The backward is Blackbox differentiation; row V corrects its update with Adaptive VSJ
(metric Q_theta, mu = 100) on the lifted program LPMP solves.

**Setup.** Python 3.10, a CUDA GPU, cmake, gcc >= 8 and the HDF5 C++ headers (`libhdf5-dev`), which LPMP's build looks
for.

```bash
cd graph_matching
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

**LPMP.** The solver is built from LPMP's repository at the commit BB-GM's runs used, with `lpmp_duals.patch`, which
adds accessors of the solver's dual state to its Python binding; the adaptive weights of VSJ read them. LPMP pins a
DD_ILP commit that no longer exists upstream; the `update-index` line pins one that does.

```bash
git clone https://github.com/LPMP/LPMP.git third_party/LPMP && cd third_party/LPMP
git checkout 3bd1f2735be943d874d44e155ccc79e79f55c741
git update-index --cacheinfo 160000,c8d58abd82fad89265bb869735f77c8b0051f7d7,external/DD_ILP
git submodule update --init --recursive
git apply ../../lpmp_duals.patch
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-Wno-changes-meaning \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$PWD/../bindings -DPYTHON_EXECUTABLE=$(which python)
cmake --build . --target graph_matching_py -- -j8
cd ../../.. && export PYTHONPATH=$PWD/third_party/LPMP
```

`-Wno-changes-meaning` lets gcc 13 and later compile LPMP's `meta` library. With HDF5 outside the system paths, add
`-DHDF5_ROOT=<its prefix> -DCMAKE_POLICY_DEFAULT_CMP0074=NEW` to the first `cmake`.

**Data.** Pascal VOC 2011, the keypoint annotations of [Bourdev and Malik](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/shape/poselets/)
and BB-GM's split of the objects into training and test:

```bash
DATA=/path/to/PascalVOC && mkdir -p $DATA && cd $DATA
curl -LO https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/shape/poselets/voc2011_keypoints_Feb2012.tgz
curl -LO http://host.robots.ox.ac.uk/pascal/VOC/voc2011/VOCtrainval_25-May-2011.tar
curl -LO https://github.com/martius-lab/blackbox-deep-graph-matching/raw/master/data/split/voc2011_pairs.npz
tar xzf voc2011_keypoints_Feb2012.tgz && tar xf VOCtrainval_25-May-2011.tar && mv TrainVal/VOCdevkit/VOC2011 .
```

| File | Size | sha256 |
|---|---|---|
| `voc2011_keypoints_Feb2012.tgz` | 8.4 MB | `c902ba7af65d97289b9b4d7361005e6e9dc1e3cea679fe3fc18cfb792a6a2fdf` |
| `VOCtrainval_25-May-2011.tar` | 1.8 GB | `0a7f5f5d154f7290ec65ec3f78b72ef72c6d93ff6d79acd40dc222a9ee5248ba` |
| `voc2011_pairs.npz` | 0.7 MB | `ef2f8767c15a13db9694268e6a00fd8ddaf06687b733d4d50d9acf4f87469179` |

**Train.** One run is one row and one seed: 10 epochs of 2000 batches of 8 random training pairs, Adam at learning rate
2e-3 (2e-5 for VGG16) halved after every second epoch, and a test on 1000 random pairs of each class after every epoch.
The last test is the result; `metrics.json` holds it per class. torchvision downloads VGG16's ImageNet weights on first
use.

```bash
python run_rows.py --data $DATA -j 3 --gpus 0 1 2   # rows H, S and V on seeds 123, 124 and 125
python make_table.py                                # trained rows against the paper
```

`--rows V --seeds 123` trains one run; `-j` is the number of runs at a time, `--gpus` the devices they are spread over
and `-n` prints the runs that would start. A seed fixes the initial weights and the training and test pairs. The
paper's runs took 1 h 40 min to 2 h each on one NVIDIA H100 or H200 GPU; LPMP runs on the CPU beside two data workers.

### Expected results

Values of Table 15: accuracy and F1 (%), mean +- sample std over seeds 123, 124 and 125; higher is better. Accuracy is
the recall of the true correspondences and F1 is computed from the true and false positives and false negatives pooled
over the pairs of a class; both are averaged over the 20 classes. `gm_rows.json` holds the configurations.

| Row | Method | Loss | Accuracy | F1 |
|---|---|---|---|---|
| H | Blackbox | Hamming | 64.90 +- 0.47 | 62.45 +- 0.37 |
| S | Blackbox | Squared | 65.31 +- 0.68 | 62.17 +- 0.70 |
| V | Blackbox + Adaptive VSJ | Squared | 65.06 +- 0.50 | 62.00 +- 0.48 |

Row V corrects the update on the lifted program of the paper's squared-loss runs, with one pairwise block per directed
edge of the first graph, and solves the Schur system of the correction by conjugate gradients to an absolute residual
of 1e-4 in at most 500 steps.

### Files

- `data.py`: Pascal VOC pairs, Delaunay graphs and batches; the random draws follow BB-GM's order.
- `model.py`: the network. `lpmp.py`: the LPMP layer and Blackbox's update. `lpmp_vsj.py`: the VSJ correction of that
  update, with the projection of the library in `../vsj`.
- `train.py`: training and test of one run. `run_rows.py`, `make_table.py`, `gm_rows.json`: the rows of Table 15.

### Third-party code

[BB-GM](https://github.com/martius-lab/blackbox-deep-graph-matching) and [LPMP](https://github.com/LPMP/LPMP) carry no
license. This folder is written anew after BB-GM's method and protocol and contains no code of either; LPMP is
downloaded and built by the steps above, and `lpmp_duals.patch` holds only our additions to its Python binding.
SplineConv comes from PyTorch Geometric (MIT) and VGG16 from torchvision (BSD-3-Clause).
