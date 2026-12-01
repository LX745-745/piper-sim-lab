#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $# -gt 1 || (${1:-} != '' && ${1:-} != '--simulation') ]]; then
  printf '%s\n' 'Usage: bash setup.sh [--simulation]' >&2
  exit 2
fi

python_command="${PYTHON:-python}"
"$python_command" -m venv .venv
venv_python=.venv/bin/python
if [[ ! -x "$venv_python" ]]; then
  venv_python=.venv/Scripts/python.exe
fi

if [[ ${1:-} == --simulation ]]; then
  "$venv_python" -m pip install -r requirements.txt
else
  "$venv_python" -m pip install numpy==2.3.5
fi
printf 'Environment ready. Python executable: %s\n' "$venv_python"
