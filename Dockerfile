# 基于CUDA 12.1的基础镜像
FROM ubuntu22.04-cuda12.1-conda:diffuser

# 设置工作目录
WORKDIR /workspace

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/root/miniconda3/bin:$PATH
ENV CONDA_DEFAULT_ENV=xsam
ENV CONDA_PREFIX=/root/miniconda3/envs/xsam

# 安装必要的系统依赖（包括 OpenCV 需要的库）
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    vim \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 配置conda网络设置（增加超时和重试）
RUN conda config --set remote_read_timeout_secs 600.0 && \
    conda config --set remote_connect_timeout_secs 120.0 && \
    conda config --set show_channel_urls yes && \
    conda config --set ssl_verify true

# 复制conda环境文件
COPY xsam_environment.yml /tmp/xsam_environment.yml

# 创建xsam conda环境（带重试机制和错误处理）
# 使用多次重试来处理网络中断问题，最多重试5次
RUN MAX_RETRIES=5 && \
    RETRY_COUNT=0 && \
    SUCCESS=0 && \
    while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do \
        echo "========================================" && \
        echo "尝试创建conda环境 (第 $((RETRY_COUNT+1))/$MAX_RETRIES 次)..." && \
        echo "========================================" && \
        if conda env create -f /tmp/xsam_environment.yml 2>&1; then \
            echo "✓ 环境创建成功！" && \
            SUCCESS=1 && \
            break; \
        else \
            RETRY_COUNT=$((RETRY_COUNT+1)) && \
            if [ $RETRY_COUNT -lt $MAX_RETRIES ]; then \
                WAIT_TIME=$((RETRY_COUNT*15)) && \
                echo "✗ 创建失败，等待 ${WAIT_TIME} 秒后重试..." && \
                echo "清理可能的部分安装..." && \
                conda env remove -n xsam -y 2>/dev/null || true && \
                sleep ${WAIT_TIME}; \
            fi; \
        fi; \
    done && \
    if [ $SUCCESS -eq 0 ]; then \
        echo "========================================" && \
        echo "错误: 所有重试都失败了，无法创建conda环境" && \
        echo "请检查网络连接或环境文件配置" && \
        echo "========================================" && \
        exit 1; \
    fi && \
    conda clean -afy && \
    echo "清理conda缓存完成"

# 激活xsam环境并设置PATH
ENV PATH=/root/miniconda3/envs/xsam/bin:$PATH

# 复制项目代码（使用.dockerignore排除不需要的文件）
COPY . /workspace/X-SAM

# 设置工作目录为项目目录
WORKDIR /workspace/X-SAM

# 安装项目依赖（如果需要）
RUN /root/miniconda3/envs/xsam/bin/pip install --no-cache-dir -e . || true

# 安装 panopticapi（通过 git，因为 PyPI 上没有该包）
RUN /root/miniconda3/envs/xsam/bin/pip install --no-cache-dir git+https://github.com/cocodataset/panopticapi.git

# 验证关键依赖是否已安装
RUN /root/miniconda3/envs/xsam/bin/python -c "import mmengine; print(f'mmengine version: {mmengine.__version__}')" && \
    /root/miniconda3/envs/xsam/bin/python -c "import torch; print(f'torch version: {torch.__version__}')" && \
    /root/miniconda3/envs/xsam/bin/python -c "import transformers; print(f'transformers version: {transformers.__version__}')" && \
    echo "✓ 所有关键依赖验证通过"

# 设置默认命令
CMD ["/bin/bash"]

