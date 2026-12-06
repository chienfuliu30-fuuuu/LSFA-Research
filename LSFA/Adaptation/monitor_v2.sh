#!/usr/bin/env bash

while true
do
    echo "========================================"
    date '+%Y-%m-%d %H:%M:%S'

    echo "===== System Memory ====="
    free -m

    echo "===== Python Processes ====="
    ps -eo pid,comm,rss,vsz,%mem,args \
        --sort=-rss | grep '[p]ython' | head -n 8

    echo "===== GPU Memory ====="
    nvidia-smi \
        --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu \
        --format=csv,noheader,nounits

    sleep 5
done
