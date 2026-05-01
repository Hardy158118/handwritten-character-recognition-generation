#!/usr/bin/env bash
set -e
DATASET=${1:-clean_emnist_byclass}
python train_classifier_torch.py --dataset "$DATASET"
python train_classifier_numpy.py --dataset "$DATASET"
python train_cvae.py --dataset "$DATASET"
python train_diffusion.py --dataset "$DATASET"
python train_adv.py --dataset "$DATASET" --clean-checkpoint checkpoints/classifier/classifier_best.pt
