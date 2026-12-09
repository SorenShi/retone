# vendor/

Copies of the code the adapters were trained with (checksums in VENDOR_SHA256.txt; only comments were tidied for
the release).
Do not edit: the deployment must run the same estimator / features / networks as the training benchmark.

- `tone/`, `impedance/`: the ReTone run-time for the Unitree G1 (onboard estimator, momentum observer, features,
  forward model, tone layer + restoration network)
- `sonic_capture_v3/`, `benchmark_scalebfm_variants.py`: the ScaleBFM-M policy wrapper and observation construction
  used by the benchmark
- `retone_x2/`: the AgiBot X2 Ultra build of the run-time (see its README)
