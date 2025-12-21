#!/bin/bash
# Docker 环境修复脚本
# 用于修复因环境创建不完整导致的缺失依赖问题

set -e

echo "=========================================="
echo "🔧 开始修复 Docker 环境依赖..."
echo "=========================================="

# 安装系统依赖（OpenCV 需要的库）
echo "📦 安装系统依赖库..."
apt-get update -qq && apt-get install -y -qq \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    > /dev/null 2>&1 || echo "⚠️  系统依赖安装失败，可能需要 root 权限"

# 激活 xsam 环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate xsam

# 验证 Python 环境
echo "📌 当前 Python 环境:"
echo "   Python: $(which python)"
echo "   Python 版本: $(python --version)"
echo "   Conda 环境: $CONDA_DEFAULT_ENV"
echo ""

# 定义需要安装的关键依赖（从 xsam_environment.yml 中提取）
echo "📦 安装关键依赖包..."

# 核心依赖
pip install --no-cache-dir mmengine==0.10.6
pip install --no-cache-dir transformers==4.48.0
pip install --no-cache-dir transformers-stream-generator==0.0.5

# 其他可能缺失的依赖
pip install --no-cache-dir peft==0.17.1
pip install --no-cache-dir datasets==4.4.1
pip install --no-cache-dir accelerate==1.11.0
pip install --no-cache-dir einops==0.8.1
pip install --no-cache-dir loguru==0.7.3
pip install --no-cache-dir openpyxl==3.1.5
pip install --no-cache-dir scikit-image==0.25.2
pip install --no-cache-dir scipy==1.15.3
pip install --no-cache-dir sentencepiece==0.2.1
pip install --no-cache-dir tiktoken==0.12.0

# 安装 panopticapi（通过 git）
echo "📦 安装 panopticapi..."
pip install --no-cache-dir git+https://github.com/cocodataset/panopticapi.git

echo ""
echo "=========================================="
echo "✅ 验证安装结果..."
echo "=========================================="

# 验证关键依赖
python -c "
import sys
print('Python 路径:', sys.executable)
print('')

errors = []
try:
    import mmengine
    print('✓ mmengine:', mmengine.__version__)
except ImportError as e:
    errors.append('mmengine')
    print('✗ mmengine:', e)

try:
    import torch
    print('✓ torch:', torch.__version__)
except ImportError as e:
    errors.append('torch')
    print('✗ torch:', e)

try:
    import transformers
    print('✓ transformers:', transformers.__version__)
except ImportError as e:
    errors.append('transformers')
    print('✗ transformers:', e)

try:
    import xtuner
    print('✓ xtuner:', xtuner.__version__)
except ImportError as e:
    errors.append('xtuner')
    print('✗ xtuner:', e)

try:
    import panopticapi
    print('✓ panopticapi: 已安装')
except ImportError as e:
    errors.append('panopticapi')
    print('✗ panopticapi:', e)

try:
    import peft
    print('✓ peft:', peft.__version__)
except ImportError as e:
    errors.append('peft')
    print('✗ peft:', e)

if errors:
    print('')
    print('❌ 以下依赖安装失败:', ', '.join(errors))
    sys.exit(1)
else:
    print('')
    print('✅ 所有关键依赖已成功安装！')
"

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ 环境修复完成！"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "❌ 环境修复失败，请检查错误信息"
    echo "=========================================="
    exit 1
fi

