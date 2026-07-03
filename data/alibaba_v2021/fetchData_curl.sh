#!/bin/bash

url='http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces'

mkdir -p data
cd data

mkdir -p Node
mkdir -p MSResource
mkdir -p MSRTQps
mkdir -p MSCallGraph

cd Node

# Download Node data
echo "=== Downloading Node_0.tar.gz ==="
curl -C - -O --retry 999 --retry-connrefused --connect-timeout 50 "${url}/node/Node_0.tar.gz"

cd ../MSRTQps

# Download MSRTQps data (25 files: 0-24)
for i in $(seq 0 24); do
    echo "=== Downloading MSRTQps_${i}.tar.gz ==="
    curl -C - -O --retry 999 --retry-connrefused --connect-timeout 50 "${url}/MSRTQps/MSRTQps_${i}.tar.gz"
done

cd ../MSCallGraph

# Download MSCallGraph data (145 files: 0-144)
for i in $(seq 0 144); do
    echo "=== Downloading MSCallGraph_${i}.tar.gz ==="
    curl -C - -O --retry 999 --retry-connrefused --connect-timeout 50 "${url}/MSCallGraph/MSCallGraph_${i}.tar.gz"
done

cd ../MSResource

# Download MSResource data (12 files: 0-11)
for i in $(seq 0 11); do
    echo "=== Downloading MSResource_${i}.tar.gz ==="
    curl -C - -O --retry 999 --retry-connrefused --connect-timeout 50 "${url}/MSResource/MSResource_${i}.tar.gz"
done

echo "✅ All downloads complete!"
