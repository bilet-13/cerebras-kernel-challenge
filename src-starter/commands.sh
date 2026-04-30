#!/usr/bin/env bash
set -e

echo "Compiling CSL for v0 (1x1 PE)..."
# 使用 wse2 架構 (與你之前跑 tutorial 的指令一致)
# --fabric-dims 設定為 3,3 是為了滿足 1x1 網格的邊界路由需求
cslc ./layout.csl --arch=wse2 --fabric-dims=8,3 --fabric-offsets=4,1 -o out --memcpy --channels=1

echo "Running simulation..."
cs_python run.py