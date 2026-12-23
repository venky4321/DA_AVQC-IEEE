# Reproduce every result, table and figure of the replication package and rebuild the manuscript.
# Usage (PowerShell):  .\reproduce.ps1 [-Workers 15] [-SkipExperiments]
param([int]$Workers = 15, [switch]$SkipExperiments)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python -m pip install -r requirements.txt
python download_data.py
if (-not $SkipExperiments) {
    python experiments.py --suite all --seeds 10 --workers $Workers      # principal, real, family, threshold, aer, timing
    python experiments_rev.py --suite all --workers $Workers             # imbalance, disjoint, long
}
python aggregate.py          # results/tables.md, results/figures/*
python aggregate_rev.py      # results/rev_tables.json, results/figures/rev_*.png

Set-Location manuscript
python build_tables.py       # manuscript/tables/*.tex + data/table23_check.txt
if (Get-Command tectonic -ErrorAction SilentlyContinue) { tectonic -X compile main.tex --keep-intermediates -Z search-path=xetex; python check_refs.py }
elseif (Get-Command pdflatex -ErrorAction SilentlyContinue) { pdflatex main.tex; pdflatex main.tex }
else { Write-Host "No LaTeX engine found; upload manuscript/ to Overleaf or install tectonic." }
