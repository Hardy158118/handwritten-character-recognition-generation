from __future__ import annotations

import argparse

from datasets.data_utils import DATASET_CHOICES, make_config
from gradio_app.app import create_demo
from utils.paths import ensure_project_dirs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()

    cfg = make_config(args.dataset)
    ensure_project_dirs(cfg)
    demo = create_demo(cfg)
    demo.launch(server_name=args.host, server_port=args.port)
