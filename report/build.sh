#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "${1-}" in
  "") entry=main.tex ;;
  --private) entry=private.tex ;;
  *) echo "Usage: sh report/build.sh [--private]" >&2; exit 2 ;;
esac
report_python=${PYTHON:-python3}
"$report_python" fetch_style.py
"$report_python" build_evidence.py
"$report_python" publication_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build "$entry"
