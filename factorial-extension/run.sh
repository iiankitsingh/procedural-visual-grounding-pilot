#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -m unittest -v test_factorial.py
sha256sum -c FROZEN_FACTORIAL.sha256
python3 factorial.py generate --split dev
python3 factorial.py predict --split dev
python3 factorial.py score --split dev
python3 factorial.py generate --split test
python3 factorial.py predict --split test
python3 factorial.py score --split test
python3 factorial.py summarize
python3 audit.py
