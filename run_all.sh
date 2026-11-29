#!/usr/bin/env bash
set -e
python -m src.download_data
python -m src.train_url
python -m src.train_sms
python -m src.explain
python -m src.train_transformer --task sms            # use a GPU / Colab
python -m src.train_transformer --task url --max_train 30000
python -m src.report
