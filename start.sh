#!/bin/sh
# One process: the rate limits rely on it. The app reads proxy headers itself and
# writes its own log line, because Uvicorn's would contain visitors' addresses.
# WebSockets are off for the same reason: the app has none, and Uvicorn logs the
# address of anyone who tries one.

# PyTorch starts one thread per CPU of the whole machine, which is slow when the
# container may only use two of them.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-7860}" --workers 1 --no-proxy-headers --no-access-log --ws none
