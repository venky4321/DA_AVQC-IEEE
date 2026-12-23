#!/usr/bin/env bash
# Reproduce every result, table and figure of the replication package and rebuild the manuscript.
# Usage:  ./reproduce.sh [workers] [--skip-experiments]
set -euo pipefail
cd "$(dirname "$0")"
WORKERS="${1:-15}"

python -m pip install -r requirements.txt
python download_data.py
if [[ "${2:-}" != "--skip-experiments" ]]; then
  python experiments.py --suite all --seeds 10 --workers "$WORKERS"
  python experiments_rev.py --suite all --workers "$WORKERS"
fi
python aggregate.py
python aggregate_rev.py

cd manuscript
python build_tables.py
if command -v tectonic >/dev/null; then tectonic -X compile main.tex --keep-intermediates -Z search-path=xetex && python check_refs.py
elif command -v pdflatex >/dev/null; then pdflatex main.tex && pdflatex main.tex
else echo "No LaTeX engine found; upload manuscript/ to Overleaf or install tectonic."; fi
