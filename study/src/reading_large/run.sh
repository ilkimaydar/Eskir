#!/bin/bash
# The run with the two larger models. It puts the files of this folder over a copy of src/reading, adds the plans and starts gpu_main.py: about 33 minutes on one NVIDIA A100 with 80 GB.
# Usage: bash src/reading_large/run.sh NEW_FOLDER        the results come into NEW_FOLDER/out, in the form of results/reading/MEM-51
set -e
S=$(cd "$(dirname "$0")/../.." && pwd); mkdir -p "$1/code"; W=$(cd "$1" && pwd)
cp -r "$S"/src/reading/. "$W"/code/; cp -r "$S"/src/reading_large/. "$W"/; cp "$S"/plans/PLAN_SEALED*.md "$W"/code/
cd "$W"; python3 gpu_main.py "$(cat code/PLAN_SEALED.md code/PLAN_SEALED_AMENDMENT_1.md | sha256sum | cut -c1-64)" "$(sha256sum code/PLAN_SEALED_AMENDMENT_3.md | cut -c1-64)"
