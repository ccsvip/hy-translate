# HY-MT Translation Model Docker Image
# Use official vLLM image (already has PyTorch, CUDA, vLLM pre-installed)
FROM vllm/vllm-openai:latest

# Set environment variables
ENV MODEL_PATH=/models/HY-MT1.5-1.8B
ENV PORT=8800

# Use Tsinghua PyPI mirror (China)
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    && pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn

# Install additional dependencies
RUN pip install --upgrade transformers accelerate sentencepiece tiktoken fastapi uvicorn

# Create model directory
RUN mkdir -p /models

# Create app directory
WORKDIR /app

# Copy application files
COPY app/ /app/
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# Expose port
EXPOSE 8800

# Use entrypoint script for auto GPU/CPU detection
ENTRYPOINT ["/bin/bash"]
CMD ["/app/entrypoint.sh"]
