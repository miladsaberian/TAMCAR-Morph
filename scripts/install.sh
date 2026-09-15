#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" -m pip install --upgrade pip setuptools wheel
"${PYTHON_BIN}" -m pip install -r requirements.txt
"${PYTHON_BIN}" -m pip install -e ./external/causal_conv1d --no-build-isolation
"${PYTHON_BIN}" -m pip install -e ./external/mamba --no-build-isolation
"${PYTHON_BIN}" -m pip install -e . --no-build-isolation

