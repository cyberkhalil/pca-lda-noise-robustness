# Data sources

| Dataset | Source | Local path |
|---|---|---|
| UCI Optical Digits (8x8) | https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits | `data/optdigits.tra`, `data/optdigits.tes` |
| MNIST (28x28) | https://storage.googleapis.com/cvdf-datasets/mnist/ | `data_extra/*-ubyte.gz` (not redistributed in the ZIP) |
| ORL/AT&T faces | https://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip | `data_extra/att_faces/` (not redistributed in the ZIP) |
| USPS digits | https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/ | `data_extra/usps/` (not redistributed in the ZIP) |
| Fashion-MNIST | https://github.com/zalandoresearch/fashion-mnist | `data_extra/fashion/` (not redistributed in the ZIP) |
| MNIST-C | https://zenodo.org/records/3239543 | `data_extra/mnist_c/` (not redistributed in the ZIP) |

All datasets are public benchmarks. MNIST, ORL, USPS, Fashion-MNIST and MNIST-C are downloaded by the user and are not included in the submission archive to keep it small; the code reads them from `data_extra/`.
