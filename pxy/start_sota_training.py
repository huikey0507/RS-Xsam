#!/usr/bin/env python3
"""
启动SOTA数据集的X-SAM Stage 1训练
"""

import os
import sys
import subprocess
from pathlib import Path

def check_environment():
    """检查训练环境"""
    print("🔍 检查训练环境...")
    
    # 检查当前目录
    current_dir = Path.cwd()
    print(f"   当前目录: {current_dir}")
    
    # 检查是否在X-SAM目录
    if "X-SAM" not in str(current_dir):
        print("   ⚠️  建议在X-SAM目录下运行训练")
    
    # 检查配置文件
    config_path = Path("xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py")
    if config_path.exists():
        print(f"   ✅ 配置文件存在: {config_path}")
    else:
        print(f"   ❌ 配置文件不存在: {config_path}")
        return False
    
    # 检查数据目录
    data_dir = Path("xsam_data/sota")
    if data_dir.exists():
        print(f"   ✅ 数据目录存在: {data_dir}")
        
        # 检查数据文件
        required_items = ["images", "panoptic_labels", "annotations.json"]
        for item in required_items:
            item_path = data_dir / item
            if item_path.exists():
                if item_path.is_dir():
                    file_count = len(list(item_path.glob("*")))
                    print(f"      ✅ {item}: {file_count} 个文件")
                else:
                    print(f"      ✅ {item}: 文件存在")
            else:
                print(f"      ❌ {item}: 不存在")
                return False
    else:
        print(f"   ❌ 数据目录不存在: {data_dir}")
        return False
    
    # 检查模型初始化目录
    init_dir = Path("inits")
    if init_dir.exists():
        print(f"   ✅ 模型初始化目录存在: {init_dir}")
        
        # 检查必要的模型文件
        required_models = ["sam-vit-large", "mask2former-swin-large-coco-panoptic"]
        for model in required_models:
            model_path = init_dir / model
            if model_path.exists():
                print(f"      ✅ {model}: 存在")
            else:
                print(f"      ⚠️  {model}: 不存在（训练时会自动下载）")
    else:
        print(f"   ⚠️  模型初始化目录不存在: {init_dir}")
    
    print()
    return True

def start_training():
    """启动训练"""
    print("🚀 启动SOTA数据集训练...")
    
    # 训练命令
    train_cmd = [
        "python", "-m", "xtuner.cli.train",
        "xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py",
        "--deepspeed", "deepspeed_configs/ds_config_zero2.json"
    ]
    
    print(f"   训练命令: {' '.join(train_cmd)}")
    print()
    
    # 询问是否继续
    response = input("是否开始训练？(y/n): ").strip().lower()
    if response not in ['y', 'yes', '是']:
        print("训练已取消")
        return
    
    try:
        print("开始训练...")
        print("按 Ctrl+C 可以停止训练")
        print("-" * 50)
        
        # 启动训练进程
        process = subprocess.Popen(
            train_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # 实时输出训练日志
        for line in process.stdout:
            print(line.rstrip())
        
        # 等待训练完成
        process.wait()
        
        if process.returncode == 0:
            print("✅ 训练完成！")
        else:
            print(f"❌ 训练失败，返回码: {process.returncode}")
            
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        if 'process' in locals():
            process.terminate()
            print("训练进程已终止")
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")

def show_training_info():
    """显示训练信息"""
    print("📋 SOTA数据集训练信息:")
    print("   🎯 任务类型: Stage 1 全景分割微调")
    print("   🏷️  数据集: SOTA全景分割数据集")
    print("   🖼️  图像数量: 根据实际数据")
    print("   🏷️  类别数量: 根据实际数据")
    print("   🔧 模型: SAM-Large + Mask2Former")
    print("   📊 批次大小: 2 (累积步数: 2)")
    print("   🎓 学习率: 1e-4")
    print("   ⏱️  训练轮数: 20")
    print("   💾 保存频率: 每1000步")
    print()

def main():
    """主函数"""
    print("🎯 X-SAM SOTA数据集训练启动器")
    print("=" * 50)
    
    # 显示训练信息
    show_training_info()
    
    # 检查环境
    if not check_environment():
        print("❌ 环境检查失败，请解决问题后重试")
        return
    
    print("✅ 环境检查通过！")
    print()
    
    # 启动训练
    start_training()

if __name__ == "__main__":
    main() 