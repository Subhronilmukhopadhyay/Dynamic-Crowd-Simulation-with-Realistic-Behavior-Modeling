#!/bin/bash
# Opens the project notebook in the browser with the right Python environment.
# Ctrl+C here stops it.
cd "$(dirname "$0")" || exit 1
exec .venv/bin/jupyter lab --ip=127.0.0.1 Final_result.ipynb
