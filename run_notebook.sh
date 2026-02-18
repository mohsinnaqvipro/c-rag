#!/bin/bash
# Run notebook with venv (requirements.txt packages)
cd "$(dirname "$0")"
source venv/bin/activate
jupyter notebook main.ipynb
