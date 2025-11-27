#!/usr/bin/env python
"""
X-SAM Stage 3 恢复训练脚本
用于从中断的checkpoint继续训练
"""

import os
import sys
import subprocess
from pathlib import Path

# 项目根目录
project_root = Path(__file__).parent.parent
os.chdir(project_root)

# Stage 3配置文件路径（使用自定义数据的配置）
stage3_config = "xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune3.py"

# 默认checkpoint路径（从last_checkpoint文件读取，或使用iter_2000.pth）
default_checkpoint = "wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune3/iter_2000.pth"

def find_latest_checkpoint():
    """查找最新的checkpoint"""
    # 首先尝试读取last_checkpoint文件
    last_checkpoint_file = project_root / "wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune3/last_checkpoint"
    
    if last_checkpoint_file.exists():
        with open(last_checkpoint_file, 'r') as f:
            checkpoint_path = f.read().strip()
            # 转换为相对路径
            if checkpoint_path.startswith(str(project_root)):
                checkpoint_path = Path(checkpoint_path).relative_to(project_root)
            else:
                checkpoint_path = Path(checkpoint_path)
            
            if (project_root / checkpoint_path).exists():
                return str(checkpoint_path)
    
    # 如果last_checkpoint不存在或路径无效，使用默认路径
    default_path = project_root / default_checkpoint
    if default_path.exists():
        return default_checkpoint
    
    return None

def check_checkpoint(checkpoint_path):
    """检查checkpoint是否存在"""
    full_path = project_root / checkpoint_path
    if not full_path.exists():
        print(f"❌ 错误: Checkpoint不存在: {full_path}")
        return False
    
    # 检查checkpoint目录下是否有必要的文件
    if full_path.is_dir():
        model_file = full_path / "mp_rank_00_model_states.pt"
        if not model_file.exists():
            print(f"⚠️  警告: Checkpoint目录存在，但未找到模型文件: {model_file}")
            print(f"   继续尝试恢复训练...")
    
    print(f"✅ Checkpoint存在: {full_path}")
    return True

def resume_training():
    """恢复Stage 3训练"""
    print("=" * 60)
    print("X-SAM Stage 3 恢复训练")
    print("=" * 60)
    
    # 查找最新的checkpoint
    checkpoint_path = find_latest_checkpoint()
    
    if checkpoint_path is None:
        print("❌ 错误: 未找到可用的checkpoint")
        print(f"   请检查以下路径:")
        print(f"   - {project_root / default_checkpoint}")
        print(f"   - {project_root / 'wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune3/last_checkpoint'}")
        sys.exit(1)
    
    # 检查checkpoint
    if not check_checkpoint(checkpoint_path):
        sys.exit(1)
    
    # 检查配置文件
    config_path = project_root / stage3_config
    if not config_path.exists():
        print(f"❌ 错误: 配置文件不存在: {config_path}")
        sys.exit(1)
    
    print(f"✅ 配置文件存在: {config_path}")
    print(f"📂 工作目录: {project_root}")
    print(f"🔄 恢复checkpoint: {checkpoint_path}")
    print()
    
    # 确定工作目录
    work_dir = project_root / "wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune3"
    code_dir = work_dir / "xsam"
    
    # 检查code_dir是否存在，如果不存在则使用原始路径
    if not code_dir.exists():
        code_dir = project_root / "xsam" / "xsam"
    
    # 获取GPU数量
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True)
        gpu_count = len(result.stdout.strip().split('\n')) if result.returncode == 0 else 1
    except:
        gpu_count = 1
    
    # 设置环境变量
    env = os.environ.copy()
    env['ROOT_DIR'] = str(project_root) + '/'
    env['DATA_DIR'] = str(project_root / 'datas') + '/'
    env['INIT_DIR'] = str(project_root / 'inits') + '/'
    env['WORK_DIR'] = str(project_root / 'wkdrs') + '/'
    env['LMUData'] = str(project_root / 'datas/LMUData')
    env['HF_HOME'] = str(project_root / 'inits/huggingface')
    env['TRANSFORMERS_OFFLINE'] = '1'
    env['TRANSFORMERS_VERBOSITY'] = 'error'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env['XTUNER_DATASET_TIMEOUT'] = '120'
    env['TORCH_NCCL_ASYNC_ERROR_HANDLING'] = '1'
    env['NCCL_NET_GDR_LEVEL'] = '2'
    env['MKL_NUM_THREADS'] = '4'
    env['OMP_NUM_THREADS'] = '4'
    env['NCCL_TIMEOUT'] = '36000'
    env['PYTHONPATH'] = str(code_dir) + ':' + env.get('PYTHONPATH', '')
    # 设置CODE_DIR环境变量（配置文件需要这个来解析评估图片路径）
    env['CODE_DIR'] = str(code_dir) + '/'
    
    # 构建训练命令（使用xsam/tools/train.py）
    train_script = code_dir / "xsam" / "tools" / "train.py"
    if not train_script.exists():
        # 尝试其他可能的路径
        alt_paths = [
            code_dir / "tools" / "train.py",
            project_root / "xsam" / "xsam" / "tools" / "train.py",
            project_root / "xsam" / "tools" / "train.py",
        ]
        for alt_path in alt_paths:
            if alt_path.exists():
                train_script = alt_path
                break
        else:
            print(f"❌ 错误: 找不到训练脚本 train.py")
            print(f"   尝试的路径:")
            for alt_path in alt_paths:
                print(f"   - {alt_path}")
            sys.exit(1)
    
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--nproc_per_node", str(gpu_count),
        str(train_script),
        str(config_path),
        "--work-dir", str(work_dir),
        "--launcher", "pytorch",
        "--deepspeed", "deepspeed_zero2",
        "--resume", str(project_root / checkpoint_path),
        "--seed", "1024"
    ]
    
    print("🚀 恢复训练命令:")
    print(" ".join(cmd))
    print()
    print(f"📂 工作目录: {work_dir}")
    print(f"📂 代码目录: {code_dir}")
    print(f"🔄 恢复checkpoint: {checkpoint_path}")
    print(f"🎮 GPU数量: {gpu_count}")
    print()
    
    # 切换到代码目录
    original_cwd = os.getcwd()
    os.chdir(code_dir)
    
    # 执行训练
    try:
        subprocess.run(cmd, check=True, env=env, cwd=code_dir)
    except subprocess.CalledProcessError as e:
        print(f"❌ 训练失败: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        os.chdir(original_cwd)
        sys.exit(0)
    finally:
        os.chdir(original_cwd)

if __name__ == "__main__":
    resume_training()

