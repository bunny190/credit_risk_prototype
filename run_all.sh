#!/usr/bin/env bash
set -e
pip install -r requirements.txt -q
python src/generate_data.py
python src/train.py
python src/predict.py --demo
