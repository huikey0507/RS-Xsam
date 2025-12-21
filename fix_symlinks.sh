#!/bin/bash
# 修复软链接脚本：将绝对路径软链接转换为相对路径软链接

set -e

# 配置
DATAS_DIR="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/datas"
BACKUP_DIR="${DATAS_DIR}/.symlink_backup_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "软链接修复脚本"
echo "=========================================="
echo "数据目录: ${DATAS_DIR}"
echo "备份目录: ${BACKUP_DIR}"
echo ""

# 创建备份目录
mkdir -p "${BACKUP_DIR}"

# 查找所有软链接
find "${DATAS_DIR}" -type l | while read symlink; do
    # 获取软链接的绝对路径
    symlink_abs=$(readlink -f "$symlink")
    target_abs=$(readlink -f "$symlink")
    
    # 检查是否是绝对路径软链接
    if [[ "$target_abs" == /* ]]; then
        echo "发现绝对路径软链接: $symlink"
        echo "  当前目标: $target_abs"
        
        # 获取软链接所在目录
        symlink_dir=$(dirname "$symlink")
        symlink_name=$(basename "$symlink")
        
        # 计算相对路径
        # 使用 Python 计算相对路径更可靠
        relative_path=$(python3 -c "
import os
symlink_dir = '$symlink_dir'
target = '$target_abs'
try:
    rel_path = os.path.relpath(target, symlink_dir)
    print(rel_path)
except ValueError:
    # 如果无法计算相对路径（不在同一文件系统），保持原样
    print('')
")
        
        if [ -n "$relative_path" ] && [ "$relative_path" != "." ]; then
            # 备份原软链接
            echo "  备份到: ${BACKUP_DIR}/${symlink_name}"
            cp -P "$symlink" "${BACKUP_DIR}/${symlink_name}" 2>/dev/null || true
            
            # 删除旧软链接
            rm "$symlink"
            
            # 创建新的相对路径软链接
            echo "  创建相对路径软链接: $relative_path"
            ln -s "$relative_path" "$symlink"
            
            # 验证
            if [ -e "$symlink" ]; then
                echo "  ✓ 成功"
            else
                echo "  ✗ 失败，恢复备份"
                cp -P "${BACKUP_DIR}/${symlink_name}" "$symlink" 2>/dev/null || true
            fi
        else
            echo "  警告: 无法计算相对路径，跳过"
        fi
        echo ""
    fi
done

echo "=========================================="
echo "修复完成"
echo "备份保存在: ${BACKUP_DIR}"
echo "=========================================="

