#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c FROZEN_BEFORE_OBSERVATIONS.sha256
(cd source && sha256sum -c FROZEN_FACTORIAL.sha256)
python3 -m unittest -v test_oracle.py
for stage in generate predict score summary audit; do python3 oracle.py "$stage"; done
