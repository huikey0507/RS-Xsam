# X-SAM Docker 镜像构建和使用指南

## 概述

本文档说明如何构建和使用X-SAM的Docker镜像。镜像基于CUDA 12.1，包含完整的xsam conda环境。

## 前置要求

1. 已安装Docker和NVIDIA Container Toolkit
2. 存在基础镜像: `ubuntu22.04-cuda12.1-conda:diffuser`
3. 本地有xsam conda环境（用于导出环境配置）

## 文件说明

- `Dockerfile`: Docker镜像构建文件
- `.dockerignore`: Docker构建时忽略的文件列表
- `xsam_environment.yml`: Conda环境配置文件
- `build_docker.sh`: 镜像构建脚本
- `run_docker.sh`: 容器运行脚本

## 构建镜像

### 方法1: 使用构建脚本（推荐）

```bash
# 使用默认名称和标签
./build_docker.sh

# 或指定自定义名称和标签
./build_docker.sh xsam cuda12.1
```

### 方法2: 直接使用docker build

```bash
# 首先导出conda环境（如果还没有）
conda activate xsam
conda env export --no-builds > xsam_environment.yml

# 构建镜像
docker build -t xsam:cuda12.1 -f Dockerfile .
```

## 运行容器

### 方法1: 使用运行脚本（推荐）

```bash
# 使用默认镜像
./run_docker.sh

# 或指定镜像名称和标签
./run_docker.sh xsam cuda12.1

# 运行特定命令
./run_docker.sh xsam cuda12.1 python train.py
```

### 方法2: 直接使用docker run

```bash
# 基本运行（交互式）
docker run --gpus all -it --rm \
    --name xsam_container \
    -v $(pwd):/workspace/X-SAM \
    -v /mnt_llm_A100_V1:/mnt_llm_A100_V1 \
    -w /workspace/X-SAM \
    xsam:cuda12.1

# 运行训练脚本
docker run --gpus all -it --rm \
    --name xsam_container \
    -v $(pwd):/workspace/X-SAM \
    -v /mnt_llm_A100_V1:/mnt_llm_A100_V1 \
    -w /workspace/X-SAM \
    xsam:cuda12.1 \
    python train.py
```

## 环境说明

- **基础镜像**: `ubuntu22.04-cuda12.1-conda:diffuser`
- **CUDA版本**: 12.1
- **Python版本**: 3.10.14
- **Conda环境**: xsam (自动激活)
- **工作目录**: `/workspace/X-SAM`

## 挂载目录

容器会自动挂载：
- 当前项目目录 -> `/workspace/X-SAM`
- `/mnt_llm_A100_V1` -> `/mnt_llm_A100_V1` (数据目录)

## 验证安装

进入容器后，可以验证环境：

```bash
# 检查CUDA
nvidia-smi

# 检查Python和conda环境
python --version
conda env list

# 检查PyTorch和CUDA
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"

# 检查X-SAM模块
python -c "import xsam; print('X-SAM imported successfully')"
```

## 常见问题

### 1. 基础镜像不存在

如果提示找不到基础镜像，请先拉取或确认镜像存在：
```bash
docker images | grep cuda12.1
```

### 2. GPU不可用

确保已安装NVIDIA Container Toolkit：
```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

### 3. 环境文件路径问题

如果构建时conda环境创建失败，检查`xsam_environment.yml`中的prefix路径是否正确。

## 更新环境

如果需要更新conda环境：

1. 在本地更新xsam环境
2. 重新导出环境文件：
   ```bash
   conda activate xsam
   conda env export --no-builds > xsam_environment.yml
   ```
3. 重新构建镜像

## 注意事项

- 首次构建可能需要较长时间（下载和安装依赖）
- 确保有足够的磁盘空间（镜像可能较大）
- 建议使用`.dockerignore`排除不必要的文件以加快构建速度

