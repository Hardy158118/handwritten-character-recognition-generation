#!/usr/bin/env bash
set -e
DATASET=${1:-clean_emnist_byclass}
python evaluate_classifier.py --dataset "$DATASET"
python evaluate_cvae.py --dataset "$DATASET"
python evaluate_diffusion.py --dataset "$DATASET"
python evaluate_adv.py --dataset "$DATASET"
