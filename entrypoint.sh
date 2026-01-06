#!/bin/bash

# HY-MT Translation Service
# Uses transformers for inference (auto-detects GPU/CPU)

echo "=========================================="
echo "HY-MT Translation Service Starting..."
echo "=========================================="

# Check if NVIDIA GPU is available
if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
    echo "[INFO] NVIDIA GPU detected!"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
    echo ""
else
    echo "[INFO] No GPU detected, will use CPU mode"
    echo ""
fi

# Start the server (auto-detects GPU/CPU internally)
exec python3 /app/server.py
