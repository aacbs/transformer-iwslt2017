# Handwritten Transformer (IWSLT2017 EN↔DE)

## 概览

这是一个**手写实现的 Transformer（EncoderBlock / DecoderBlock）**，用于在 **IWSLT2017 英德翻译任务 (EN→DE)** 上进行训练与评估。项目结构清晰、功能完整，包含数据加载、模型构建、训练、验证、推理、指标评估和结果可视化等模块。

- 数据路径：`data/`
- 代码路径：`src/`
- 训练脚本：`scripts/`
- 训练结果（图 / 表格）：`results/`

## 硬件环境

- GPU: RTX 4090D (24GB) ×1
- CUDA: 11.8 
- Python: 3.10（Ubuntu 22.04） 
- PyTorch: PyTorch 2.1.2 
- CPU: 18 vCPU AMD EPYC 9754 128-Core Processor 
- 内存: 60 GB  

## 环境配置

```bash
conda create -n iwslt_tf python=3.12 -y
conda activate iwslt_tf
pip install -r requirements.txt -f https://download.pytorch.org/whl/cu121/torch_stable.html
```

## 运行命令

```bash
conda activate iwslt_tf
bash scripts/run.sh --mode train --seed 42 --epochs 23 --batch_size 1024 --lr 3e-4
```

