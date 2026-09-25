#!/bin/bash
# 生产驱动启动(cron/supervisor 通用):绝对路径,cron 的极简 PATH 也能跑
cd /home/user/shenyaxuan/Radiolaria_Production
export PYTHONPATH=/home/user/shenyaxuan/RLPE-Radiolarian-Plate-Extractor/src
exec /home/user/anaconda3/bin/conda run -n RLPE python -u production_driver.py
