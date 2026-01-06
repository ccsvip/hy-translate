#!/bin/bash

# HY-MT Translation Service Startup Script
# Auto-detects GPU and starts appropriate service

set -e

echo "=========================================="
echo "HY-MT Translation Service Deployment"
echo "=========================================="

# Configuration
MODEL_TARGET_PATH="./models/HY-MT1.5-1.8B"

# Create models directory
mkdir -p models

# Check if model already exists in target path
if [ -d "$MODEL_TARGET_PATH" ] && [ -f "$MODEL_TARGET_PATH/model.safetensors" ]; then
    echo "[OK] Model found at: $MODEL_TARGET_PATH"
else
    echo "[ERROR] Model not found at: $MODEL_TARGET_PATH"
    echo ""
    echo "Please copy model files to: $MODEL_TARGET_PATH"
    exit 1
fi

# Auto-detect GPU
GPU_AVAILABLE=false

# Check if nvidia-smi exists and works
if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
    echo "[INFO] NVIDIA GPU detected!"
    nvidia-smi --query-gpu=name,memory.total --format=csv
    
    # Check if nvidia-container-toolkit is installed
    if docker info 2>/dev/null | grep -q -i "nvidia\|gpu"; then
        GPU_AVAILABLE=true
        echo "[OK] NVIDIA Container Toolkit detected"
    else
        echo "[WARNING] NVIDIA Container Toolkit not detected"
        echo "Install with: sudo apt-get install -y nvidia-container-toolkit && sudo systemctl restart docker"
    fi
else
    echo "[INFO] No NVIDIA GPU detected, will use CPU mode"
fi

# Stop existing containers
echo ""
echo "[INFO] Stopping existing containers..."
docker compose down 2>/dev/null || true

# Build and start Docker containers
echo ""
echo "[INFO] Building Docker image..."
docker compose build

echo ""
if [ "$GPU_AVAILABLE" = true ]; then
    echo "[INFO] Starting services with GPU support..."
    docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
    MODE="GPU"
else
    echo "[INFO] Starting services in CPU mode..."
    docker compose up -d
    MODE="CPU"
fi

echo ""
echo "=========================================="
echo "Services started successfully! (Mode: $MODE)"
echo "=========================================="
echo ""
echo "API Endpoints:"
echo "  - Translation API: http://localhost:8800/v1/chat/completions"
echo "  - Web UI: http://localhost:8080"
echo ""
echo "Test translation:"
echo '  curl http://localhost:8800/v1/chat/completions -H "Content-Type: application/json" -d '"'"'{"model":"hy-mt","messages":[{"role":"user","content":"Translate the following segment into Chinese, without additional explanation.\n\nHello!"}],"max_tokens":256}'"'"''
echo ""
echo "View logs:"
echo "  docker compose logs -f hy-translate"
echo ""
echo "Stop services:"
echo "  docker compose down --remove-orphans"
