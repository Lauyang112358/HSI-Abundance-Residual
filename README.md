# HSI-Abundance-Residual

基于丰度残差的高光谱图像生成 · Hyperspectral generation with abundance residuals

## 环境与数据

请克隆本仓库的 **main** 分支。Release 的 `paper-v1` 标签用于分发权重和缓存，附件按 SHA-256 校验。每个工作单独创建 Python 3.11 环境。以下命令均在仓库根目录执行，在 Windows 使用 `.venv\Scripts\Activate.ps1`，Linux 使用 `source .venv/bin/activate`。

```bash
python -m venv .venv
# 激活环境后执行
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-paper.txt
```

训练和完整采样需要 NVIDIA CUDA。下载中断后重跑同一命令，程序会复用已校验的分卷。离线时可将 Release 对应的所有 `.zip.数字` 文件放入 `assets/downloads/`，再执行相同命令。加 `--verify` 仅校验已经解压的文件。分卷缺失、摘要不符或同名本地文件冲突时程序会停止。原始实测场景请向数据提供方申请。

## Chikusei 的配对生成

从 [Chikusei 数据页](https://naotoyokoya.com/Download.html) 获取原始场景。将影像按行、列、波段保存为 `assets/scene.npy`，形状为 (2517, 2335, 128)，保留原始整数尺度，反射率 1 对应 10000。不要翻转或裁切。程序从坐标清单中抽取 805 个训练窗口和 36 个开发窗口。

```bash
python fetch_external.py
python fetch_paper.py abundance paired64
python paper_chikusei.py
```

第一条命令从 UnmixingDM 的固定提交取回网络定义。第二条命令准备布局模型、码本、丰度细化与 Haar 细节模型、训练目标和论文配对记录。最后一条命令使用固定种子生成 64 对样本，同一对共享基础丰度及端元，只有实验组加入丰度残差。输出位于 `runs/chikusei64`。将 `complete.json` 与 `assets/paired64/complete.json` 对照。设环境变量 `SAVE_CUBES=1` 还会分批保存高光谱数组。重复实验请先改名保存原输出目录。

## Pavia Centre 的训练、采样与评分

从 [Pavia Centre 数据页](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) 获取 `Pavia.mat` 放入 assets，使用变量 `pavia`，不要换用 Pavia University。下载训练目标、三个阶段的 EMA 权重、64 对样本及参考指标。

```bash
python fetch_external.py
python fetch_paper.py pavia-ema pavia-cache
python paper_pavia.py score-cache
python paper_pavia.py sample --run runs/frozen
python paper_pavia.py score --run runs/frozen
```

`score-cache` 从归档样本和实测场景重新提取特征并核对指标。本机 64 对样本的汇总指标通过校验。在评分时设置环境变量 `SAVE_CUBES=1` 可逐幅保存合成的高光谱数组。后两条命令独立生成并计算 `runs/frozen/scores.json`。从论文训练目标重新训练时按以下顺序执行。

```bash
python paper_pavia.py train --run runs/fit
python paper_pavia.py sample --run runs/fit --trained
python paper_pavia.py score --run runs/fit
```

布局、基础丰度和细节三个阶段分别更新 3000、12800、3000 次。配置和划分见 [paper_assets](paper_assets)。本次未验证完整重训后的数值一致性。

## 用 Chikusei 训练目标与码本重训

在完成 abundance 和外部网络下载后分别运行以下命令。每个阶段独立读取冻结训练数据。新权重位于 `runs/chikusei_training`，生成结果写入 `runs/retrained64`，保留论文归档不变。

```bash
python train_chikusei.py layout
python train_chikusei.py scene
python train_chikusei.py detail
python paper_chikusei.py --trained
```

该入口从已生成的训练目标开始，不包括上游解混及码本学习。

如仅需检查安装，可单独使用 [快速检查](QUICKSTART.md)。
