#!/usr/bin/env bash
# Run TreeLearn tooling inside the isolated venv with anaconda's libstdc++ visible.
export LD_LIBRARY_PATH=/home/server/anaconda3/lib:${LD_LIBRARY_PATH:-}
exec "$(dirname "$0")/venv_mod/bin/python" "$@"
