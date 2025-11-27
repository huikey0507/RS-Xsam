#!/bin/bash
# 从 NFS 复制 xsam 环境到本地

SOURCE_ENV="/mnt_llm_A100/env/miniconda3/envs/xsam"
echo "📋 源环境路径: $SOURCE_ENV"

# 检查源环境是否存在
if [ ! -d "$SOURCE_ENV" ]; then
    echo "❌ 源环境不存在: $SOURCE_ENV"
    exit 1
fi

# 确定本地conda路径
# 优先使用检测到的 conda 路径
if command -v conda &> /dev/null; then
    CONDA_BASE=$(conda info --base 2>/dev/null)
    if [ -n "$CONDA_BASE" ] && [ -d "$CONDA_BASE" ]; then
        LOCAL_CONDA="$CONDA_BASE"
        echo "✅ 检测到 conda 路径: $LOCAL_CONDA"
    fi
fi

# 如果检测失败，尝试常见路径
if [ -z "$LOCAL_CONDA" ] || [ ! -d "$LOCAL_CONDA" ]; then
    if [ -d "/root/miniconda3" ]; then
        LOCAL_CONDA="/root/miniconda3"
    elif [ -d "$HOME/miniconda3" ]; then
        LOCAL_CONDA="$HOME/miniconda3"
    elif [ -d "/opt/miniconda3" ]; then
        LOCAL_CONDA="/opt/miniconda3"
    else
        echo "❌ 未找到本地 conda 安装"
        echo "请手动指定 conda 路径，或修改脚本中的 LOCAL_CONDA 变量"
        exit 1
    fi
fi

LOCAL_ENV="$LOCAL_CONDA/envs/xsam"
echo "📋 目标环境路径: $LOCAL_ENV"
echo ""

# 检查目标是否已存在
if [ -d "$LOCAL_ENV" ]; then
    echo "⚠️  目标环境已存在: $LOCAL_ENV"
    read -p "是否删除并重新复制? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "已取消"
        exit 0
    fi
    echo "🗑️  删除现有环境..."
    rm -rf "$LOCAL_ENV"
fi

echo "📦 开始复制环境（这可能需要几分钟）..."
echo "   从: $SOURCE_ENV"
echo "   到: $LOCAL_ENV"

# 创建目标目录
mkdir -p "$(dirname $LOCAL_ENV)"

# 复制环境（使用rsync如果可用，否则用cp）
if command -v rsync &> /dev/null; then
    echo "   使用 rsync 复制（显示进度）..."
    rsync -av --progress "$SOURCE_ENV/" "$LOCAL_ENV/" 2>&1 | grep -E "(total|files|speed)" || true
else
    echo "   使用 cp 复制..."
    cp -r "$SOURCE_ENV" "$LOCAL_ENV"
fi

echo ""
echo "🔧 修复环境路径..."

# 修复所有文件中的路径引用
echo "   修复 Python 文件..."
find "$LOCAL_ENV" -type f -name "*.py" -exec sed -i "s|$SOURCE_ENV|$LOCAL_ENV|g" {} \; 2>/dev/null || true

echo "   修复 Shell 脚本..."
find "$LOCAL_ENV" -type f -name "*.sh" -exec sed -i "s|$SOURCE_ENV|$LOCAL_ENV|g" {} \; 2>/dev/null || true

echo "   修复可执行文件..."
find "$LOCAL_ENV/bin" -type f -exec sed -i "s|$SOURCE_ENV|$LOCAL_ENV|g" {} \; 2>/dev/null || true

echo "   修复配置文件..."
find "$LOCAL_ENV" -type f \( -name "*.cfg" -o -name "*.txt" -o -name "*.ini" \) -exec sed -i "s|$SOURCE_ENV|$LOCAL_ENV|g" {} \; 2>/dev/null || true

# 修复 activate 脚本中的特殊路径
if [ -f "$LOCAL_ENV/bin/activate" ]; then
    sed -i "s|$SOURCE_ENV|$LOCAL_ENV|g" "$LOCAL_ENV/bin/activate"
fi

# 修复 conda-meta 中的路径
if [ -d "$LOCAL_ENV/conda-meta" ]; then
    find "$LOCAL_ENV/conda-meta" -type f -exec sed -i "s|$SOURCE_ENV|$LOCAL_ENV|g" {} \; 2>/dev/null || true
fi

echo ""
echo "✅ 环境复制完成！"
echo ""
echo "📝 使用方法："
echo "   方法1: conda activate xsam"
echo "   方法2: source $LOCAL_ENV/bin/activate"
echo ""
echo "🧪 测试环境："
echo "   conda activate xsam"
echo "   python -c 'import torch; print(f\"PyTorch {torch.__version__}\")'"
echo ""

