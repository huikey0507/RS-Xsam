#!/bin/bash
# 从其他服务器复制 xsam 环境

echo "🔧 从服务器复制 xsam 环境..."
echo ""

# 方案1: 如果另一个服务器可以通过SSH访问
SOURCE_SERVER="${1:-}"
SOURCE_ENV_PATH="${2:-/path/to/xsam/env}"

if [ -z "$SOURCE_SERVER" ]; then
    echo "使用方法1: 通过SSH从远程服务器复制"
    echo "  bash copy_xsam_env.sh user@server /path/to/xsam/env"
    echo ""
    echo "使用方法2: 从本地路径复制（如果已经scp或rsync复制过来）"
    echo "  bash copy_xsam_env.sh local /local/path/to/xsam/env"
    echo ""
    echo "使用方法3: 使用conda-pack打包的环境（推荐）"
    echo "  1. 在源服务器上: conda-pack -n xsam -o xsam_env.tar.gz"
    echo "  2. 复制 xsam_env.tar.gz 到当前服务器"
    echo "  3. 运行: bash copy_xsam_env.sh pack xsam_env.tar.gz"
    exit 1
fi

# 确定本地conda路径
if [ -d "/root/miniconda3" ]; then
    LOCAL_CONDA="/root/miniconda3"
elif [ -d "$HOME/miniconda3" ]; then
    LOCAL_CONDA="$HOME/miniconda3"
elif [ -d "/opt/miniconda3" ]; then
    LOCAL_CONDA="/opt/miniconda3"
else
    echo "❌ 未找到本地 conda 安装"
    exit 1
fi

LOCAL_ENV_PATH="$LOCAL_CONDA/envs/xsam"

if [ "$SOURCE_SERVER" == "pack" ]; then
    # 方案3: 使用conda-pack
    PACK_FILE="${2:-xsam_env.tar.gz}"
    if [ ! -f "$PACK_FILE" ]; then
        echo "❌ 未找到打包文件: $PACK_FILE"
        exit 1
    fi
    
    echo "📦 解压 conda-pack 环境..."
    mkdir -p "$LOCAL_ENV_PATH"
    cd "$LOCAL_ENV_PATH"
    tar -xzf "$(realpath $PACK_FILE)"
    
    echo "🔧 激活环境..."
    source "$LOCAL_ENV_PATH/bin/activate"
    conda-unpack
    
    echo "✅ 环境解压完成！"
    echo "使用方法: source $LOCAL_ENV_PATH/bin/activate"
    
elif [ "$SOURCE_SERVER" == "local" ]; then
    # 方案2: 从本地路径复制
    SOURCE_PATH="${2}"
    if [ ! -d "$SOURCE_PATH" ]; then
        echo "❌ 源路径不存在: $SOURCE_PATH"
        exit 1
    fi
    
    echo "📋 从本地路径复制: $SOURCE_PATH"
    echo "📋 目标路径: $LOCAL_ENV_PATH"
    
    read -p "是否继续? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    
    # 如果目标已存在，先删除
    if [ -d "$LOCAL_ENV_PATH" ]; then
        echo "⚠️  删除现有环境..."
        rm -rf "$LOCAL_ENV_PATH"
    fi
    
    echo "📦 复制环境文件..."
    mkdir -p "$(dirname $LOCAL_ENV_PATH)"
    cp -r "$SOURCE_PATH" "$LOCAL_ENV_PATH"
    
    echo "🔧 修复环境路径..."
    # 修复激活脚本中的路径
    find "$LOCAL_ENV_PATH" -type f -name "*.py" -exec sed -i "s|$SOURCE_PATH|$LOCAL_ENV_PATH|g" {} \;
    find "$LOCAL_ENV_PATH" -type f -name "*.sh" -exec sed -i "s|$SOURCE_PATH|$LOCAL_ENV_PATH|g" {} \;
    find "$LOCAL_ENV_PATH" -type f -name "*.txt" -exec sed -i "s|$SOURCE_PATH|$LOCAL_ENV_PATH|g" {} \;
    
    # 修复可执行文件
    find "$LOCAL_ENV_PATH/bin" -type f -exec sed -i "s|$SOURCE_PATH|$LOCAL_ENV_PATH|g" {} \;
    
    echo "✅ 环境复制完成！"
    echo "使用方法: conda activate xsam"
    
else
    # 方案1: 通过SSH复制
    echo "📋 从远程服务器复制: $SOURCE_SERVER:$SOURCE_ENV_PATH"
    echo "📋 目标路径: $LOCAL_ENV_PATH"
    
    read -p "是否继续? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    
    # 如果目标已存在，先删除
    if [ -d "$LOCAL_ENV_PATH" ]; then
        echo "⚠️  删除现有环境..."
        rm -rf "$LOCAL_ENV_PATH"
    fi
    
    echo "📦 从远程服务器复制环境..."
    mkdir -p "$(dirname $LOCAL_ENV_PATH)"
    
    # 使用rsync（推荐，可以断点续传）
    if command -v rsync &> /dev/null; then
        echo "使用 rsync 复制..."
        rsync -avz --progress "$SOURCE_SERVER:$SOURCE_ENV_PATH" "$LOCAL_ENV_PATH"
    else
        echo "使用 scp 复制..."
        scp -r "$SOURCE_SERVER:$SOURCE_ENV_PATH" "$LOCAL_ENV_PATH"
    fi
    
    echo "🔧 修复环境路径..."
    # 获取远程环境的实际路径（通过SSH获取）
    REMOTE_REAL_PATH=$(ssh "$SOURCE_SERVER" "realpath $SOURCE_ENV_PATH" 2>/dev/null || echo "$SOURCE_ENV_PATH")
    
    # 修复激活脚本中的路径
    find "$LOCAL_ENV_PATH" -type f -name "*.py" -exec sed -i "s|$REMOTE_REAL_PATH|$LOCAL_ENV_PATH|g" {} \;
    find "$LOCAL_ENV_PATH" -type f -name "*.sh" -exec sed -i "s|$REMOTE_REAL_PATH|$LOCAL_ENV_PATH|g" {} \;
    find "$LOCAL_ENV_PATH" -type f -name "*.txt" -exec sed -i "s|$REMOTE_REAL_PATH|$LOCAL_ENV_PATH|g" {} \;
    
    # 修复可执行文件
    find "$LOCAL_ENV_PATH/bin" -type f -exec sed -i "s|$REMOTE_REAL_PATH|$LOCAL_ENV_PATH|g" {} \;
    
    echo "✅ 环境复制完成！"
    echo "使用方法: conda activate xsam"
fi

