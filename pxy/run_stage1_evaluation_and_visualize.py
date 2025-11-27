#!/usr/bin/env python
"""
X-SAM Stage 1 评测和可视化脚本
用于重新运行评测并生成可视化结果
"""

import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime

# 项目根目录
project_root = Path(__file__).parent.parent
os.chdir(project_root)

# 默认路径
config_file = "xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py"

# 检查点路径（使用最新的检查点）
checkpoint_dir = project_root / "wkdrs/s1_seg_finetune/xsam_sota_s1_finetune"

def find_latest_checkpoint():
    """查找最新的检查点"""
    # 首先尝试找pytorch_model.bin
    pytorch_model = checkpoint_dir / "pytorch_model.bin"
    if pytorch_model.exists():
        return str(pytorch_model)
    
    # 否则找最新的iter_*.pth
    checkpoints = sorted(checkpoint_dir.glob("iter_*.pth"), reverse=True)
    if checkpoints:
        # 对于DeepSpeed checkpoints，需要找到mp_rank_00_model_states.pt
        latest_checkpoint_dir = checkpoints[0]
        model_states = latest_checkpoint_dir / "mp_rank_00_model_states.pt"
        if model_states.exists():
            return str(model_states)
        return str(latest_checkpoint_dir)
    
    return None

def create_output_dir():
    """创建输出目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_root / f"validation_results_{timestamp}"
    output_dir.mkdir(exist_ok=True)
    return str(output_dir)

def run_evaluation():
    """运行评测和可视化"""
    print("=" * 60)
    print("X-SAM Stage 1 评测和可视化")
    print("=" * 60)
    
    # 查找检查点
    checkpoint_path = find_latest_checkpoint()
    if not checkpoint_path:
        print("❌ 错误: 未找到检查点文件")
        print(f"请检查目录: {checkpoint_dir}")
        sys.exit(1)
    
    print(f"✅ 找到检查点: {checkpoint_path}")
    
    # 检查配置文件
    config_path = project_root / config_file
    if not config_path.exists():
        print(f"❌ 错误: 配置文件不存在: {config_path}")
        sys.exit(1)
    
    print(f"✅ 配置文件存在: {config_path}")
    
    # 创建输出目录
    output_dir = create_output_dir()
    print(f"📂 输出目录: {output_dir}")
    print()
    
    # 构建命令
    cmd = [
        sys.executable,
        "xsam/xsam/tools/validate_xsam_s1.py",
        str(config_path),
        "--checkpoint", checkpoint_path,
        "--output-dir", output_dir,
        "--seed", "42"
    ]
    
    print("🚀 运行评测命令:")
    print(" ".join(cmd))
    print()
    print("这将运行评测并生成:")
    print("  - evaluation_metrics.json: 评估指标")
    print("  - predictions.json: 预测结果")
    print("  - evaluation_report.txt: 评估报告")
    print("  - visualizations/: 可视化结果目录")
    print()
    
    # 执行评测
    try:
        subprocess.run(cmd, check=True)
        print()
        print("=" * 60)
        print("✅ 评测完成！")
        print("=" * 60)
        print(f"📊 结果保存在: {output_dir}")
        print(f"🖼️  可视化结果在: {output_dir}/visualizations/")
        print()
        print("查看可视化结果:")
        print(f"  ls -lh {output_dir}/visualizations/")
    except subprocess.CalledProcessError as e:
        print(f"❌ 评测失败: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️  评测被用户中断")
        sys.exit(0)

if __name__ == "__main__":
    run_evaluation()
