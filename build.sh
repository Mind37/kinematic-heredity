#!/bin/sh
# Regenerate all five vector figures from results/*.json and compile the paper PDF.
set -e
cd "$(dirname "$0")"
python3 make_figures.py
tectonic -X compile kinematic-heredity-paper.tex
