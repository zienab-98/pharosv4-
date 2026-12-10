#!/usr/bin/env sh
# Linux / macOS:  ./run.sh      (Windows: py -3.12 server.py)
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt && exec python3 server.py
