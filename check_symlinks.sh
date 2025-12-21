#!/bin/bash
# 检查软链接脚本：检查所有软链接是否有效

set -e

DATAS_DIR="${1:-/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/datas}"

echo "=========================================="
echo "软链接检查脚本"
echo "=========================================="
echo "检查目录: ${DATAS_DIR}"
echo ""

# 使用临时文件统计
stats_file=$(mktemp)
echo "0 0 0 0" > "$stats_file"  # broken absolute relative valid

# 查找所有软链接
while IFS= read -r symlink; do
    # 获取软链接目标
    target=$(readlink "$symlink")
    target_abs=$(readlink -f "$symlink" 2>/dev/null || echo "")
    
    # 读取当前统计
    read broken absolute relative valid < "$stats_file"
    
    # 检查软链接是否有效
    if [ -e "$symlink" ]; then
        valid=$((valid + 1))
        status="✓ 有效"
    else
        broken=$((broken + 1))
        status="✗ 失效"
    fi
    
    # 检查是绝对路径还是相对路径
    if [[ "$target" == /* ]]; then
        absolute=$((absolute + 1))
        path_type="绝对路径"
    else
        relative=$((relative + 1))
        path_type="相对路径"
    fi
    
    # 保存统计
    echo "$broken $absolute $relative $valid" > "$stats_file"
    
    echo "[$status] [$path_type] $symlink"
    echo "  目标: $target"
    if [ -n "$target_abs" ]; then
        echo "  解析后: $target_abs"
    fi
    echo ""
done < <(find "${DATAS_DIR}" -type l)

# 读取最终统计
read broken_count absolute_count relative_count valid_count < "$stats_file"
rm -f "$stats_file"

echo "=========================================="
echo "统计信息"
echo "=========================================="
echo "有效软链接: ${valid_count}"
echo "失效软链接: ${broken_count}"
echo "绝对路径: ${absolute_count}"
echo "相对路径: ${relative_count}"
echo "=========================================="

if [ $broken_count -gt 0 ]; then
    echo "警告: 发现 ${broken_count} 个失效的软链接"
    exit 1
fi

