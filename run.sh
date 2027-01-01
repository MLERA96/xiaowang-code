#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.11 .venv; fi
uv pip install --python .venv/bin/python -r requirements.lock
revision=d932ab7ad91abe889b67e4d87186d0fccec7fbc1
if [[ ! -d data-source/data ]]; then
  git submodule update --init --depth 1 data-source
fi
test "$(git -C data-source rev-parse HEAD)" = "$revision"
mkdir -p upstream/data
git -C data-source archive HEAD data | tar -xf - -C upstream
.venv/bin/python -Bu baselines.py
export PYTHONHASHSEED=0
cd proposed
for name in train fixed_q98 pisd checks; do
  ../.venv/bin/python -Bu "$name.py"
done
cd ..
.venv/bin/python -B accept.py
