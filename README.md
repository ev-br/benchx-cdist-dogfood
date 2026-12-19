# SciPy and CuPy `cdist` with pytest-benchmark

This directory is a standalone checkout. Its Python 3.13 environment already
contains a wheel of benchx built from `5d695f9`, including the pytest variants
fix and the CuPy meter. Switching branches in the adjacent benchx checkout
leaves this environment unchanged.

## Run it

```bash
cd /workspace/quansight/benchx-cdist
source .venv/bin/activate
python -m pytest -q -rs test_cdist.py
bx bench .
bx compare . --profile variants --vary backend --baseline "'numpy'" --tables --all
```

`benchx.conf.json` selects the pytest-benchmark adapter and `test_cdist.py`.
The comparison alternates which backend runs first over six rounds. Each
size gets a separate comparison. Keep the inner quotes on `'numpy'` because
benchx records strings using Python's `repr`. Use `"'cupy'"` to swap sides.
The commands above generate fresh run keys and preserve the saved runs.

## Inspect the saved comparison

Replay the original run from `store.parquet` without timing anything again.

```bash
bx compare --run-key cdist-variants --profile variants --vary backend --baseline "'numpy'" --tables --all
```

Add `--results results/cdist-variants` to read the raw JSON files directly.
The separate `bx bench` run is in `results/cdist-bench`. The two run keys
refer to independent measurements.

- [pytest output](reports/pytest.txt) and [benchx timings](reports/bench.txt)
- [Comparison tables](reports/tables.txt) and [comparison JSON](reports/compare.json)
- [Round order](reports/compare.log) and [checks against the raw observations](reports/verification.txt)

## What is timed

[The test](test_cdist.py) draws two reproducible sets of 64, 512 or 2048
three-dimensional points in double precision. It times Euclidean distance
with `scipy.spatial.distance.cdist` on NumPy arrays and
`cupyx.scipy.spatial.distance.cdist` on CuPy arrays. Input creation, GPU
transfers and correctness checks are outside the timed call. Each GPU result
is checked against the full SciPy matrix.

The CuPy cases set `benchmark.meter = "bx:cupy"` so each call waits for GPU
completion. Native pytest-benchmark has no `meter` hook, so its timed wrapper
calls the same benchx meter explicitly. NumPy runs synchronously. The
different-meter caveat in the report is expected.

The GPU path needs CUDA, CuPy and cuVS. With no visible GPU, pytest skips
the three CuPy cases. Both backends are needed for a comparison. The pinned
packages in `requirements.txt` include the local benchx wheel in `wheels/`.
To recreate the environment in a fresh copy, keep that directory and run
`uv venv --python 3.13` followed by `uv pip install -r requirements.txt`.
