#!/usr/bin/env bash
# =========================================================
# CIERI SOVEREIGN AI - LINUX RUNTIME SETUP
# =========================================================
set -e

echo "Checking Python 3 environment..."
if ! command -v python3 >/dev/null 2>&1; then
    echo "[Notice] Python 3 is required. Please install python3 (e.g. sudo apt install python3 python3-pip)."
    exit 1
fi

python3 --version
echo ""
echo "Installing runtime dependencies (llama-cpp-python, jinja2)..."
python3 -m pip install --user --upgrade llama-cpp-python jinja2 requests || pip3 install --user llama-cpp-python jinja2 requests

echo ""
echo "Setup complete! Launching Cieri..."
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
"${SCRIPT_DIR}/../bin/cieri" &
