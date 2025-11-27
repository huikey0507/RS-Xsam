#!/usr/bin/env python
"""
X-SAM Stage 3 训练启动脚本
用于启动混合微调训练
"""

import os
import sys
import subprocess
from pathlib import Path

# 项目根目录
project_root = Path(__file__).parent.parent
os.chdir(project_root)

# Stage 3配置文件路径
stage3_config = "xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune.py"

# 检查点路径
stage1_checkpoint = "wkdrs/s1_seg_finetune/xsam_sam_large_m2f_e36_gpu16_seg_finetune/pytorch_model.bin"
stage2_checkpoint = "wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain/pytorch_model.bin"

def check_checkpoints():
    """检查前两个阶段的检查点是否存在"""
    stage1_path = project_root / stage1_checkpoint
    stage2_path = project_root / stage2_checkpoint
    
    all_exist = True
    
    if not stage1_path.exists():
        print(f"❌ 错误: Stage 1检查点不存在: {stage1_path}")
        print(f"请先完成Stage 1训练")
        all_exist = False
    else:
        print(f"✅ Stage 1检查点存在: {stage1_path}")
    
    if not stage2_path.exists():
        print(f"❌ 错误: Stage 2检查点不存在: {stage2_path}")
        print(f"请先完成Stage 2训练")
        all_exist = False
    else:
        print(f"✅ Stage 2检查点存在: {stage2_path}")
    
    return all_exist

def start_training():
    """启动Stage 3训练"""
    print("=" * 60)
    print("X-SAM Stage 3 训练启动")
    print("=" * 60)
    
    # 检查检查点
    if not check_checkpoints():
        sys.exit(1)
    
    # 检查配置文件
    config_path = project_root / stage3_config
    if not config_path.exists():
        print(f"❌ 错误: 配置文件不存在: {config_path}")
        sys.exit(1)
    
    print(f"✅ 配置文件存在: {config_path}")
    print(f"📂 工作目录: {project_root}")
    print()
    
    # 构建训练命令
    cmd = [
        sys.executable, "-m", "xtuner.cli.train",
        str(config_path),
        "--deepspeed", "deepspeed_configs/ds_config_zero2.json"
    ]
    
    print("🚀 启动训练命令:")
    print(" ".join(cmd))
    print()
    
    # 执行训练
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ 训练失败: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        sys.exit(0)

if __name__ == "__main__":
    start_training()
