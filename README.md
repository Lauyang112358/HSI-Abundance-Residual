# HSI-Abundance-Residual

基于丰度残差的高光谱图像生成 · Hyperspectral generation with abundance residuals

基础丰度图描述不同地物在场景中的分布。模型以区域平均丰度为条件生成三个方向的 Haar 细节系数，再从重建结果中减去插值基准。残差与基础丰度相加后，逐像素投影到单纯形，最后用端元光谱合成高光谱图像。

本仓库可以单独克隆。下文分两条路径。**快速实验**用公开代码从头训练小规模模型，检查输入、梯度、采样和输出。**论文实验**保留原始网络和实验配置，依赖未随仓库发布的文件。快速实验的指标不能填入论文对比表。

## 1. 安装与首次运行

使用 Python 3.11。以下命令都在本仓库根目录执行。Windows PowerShell 用 `.venv\Scripts\Activate.ps1` 激活环境，macOS 或 Linux 用 `source .venv/bin/activate`。

```bash
git clone https://github.com/Lauyang112358/HSI-Abundance-Residual.git
cd HSI-Abundance-Residual
python -m venv .venv
# 先按上文激活虚拟环境
python -m pip install -r requirements.txt
python run.py all --run runs/demo
```

最后应看到 `evaluate -> runs/demo/metrics.json`。默认使用 CPU、随机种子 17 和合成数据，无需另下载模型。这个命令依次执行下面四步。需要逐步调试时改用另一个目录。

```bash
python run.py prepare  --run runs/steps
python run.py train    --run runs/steps --steps 8
python run.py generate --run runs/steps --seed 17
python run.py evaluate --run runs/steps
```

| 阶段 | 写入运行目录 | 如何检查 |
| --- | --- | --- |
| prepare | data.npz、source.json | 输入形状、是否使用合成数据、数据哈希 |
| train | model.pt | 权重、训练步数、训练种子和数据哈希 |
| generate | generated.npz、sampling.json | 生成数组、采样种子和模型哈希 |
| evaluate | metrics.json | 评价值及 synthetic 标记 |

每步必须使用同一个 `--run` 目录。默认拒绝覆盖已有文件。中途停止可以从下一步继续，重做实验请换新目录。`--steps` 是优化器更新次数。使用 CUDA 需安装与显卡匹配的 PyTorch，并在训练和生成命令后分别加 `--device cuda`。只加载自己训练或可信来源提供的权重。

## 2. 准备真实数据

请从数据提供方取得 Chikusei 高光谱场景。将原始数据中的影像变量按行、列、波段排序，保存成 `assets/scene.npy`。脚本要求形状为 `(2517, 2335, 128)`，原始记录值按 10000 缩放。若手上已有 0 到 1 的反射率，请先乘 10000。保留原坐标、方向和波段顺序，不要翻转、裁切或随机打乱。脚本按窗口读取，拒绝无效像素。

```python
# cube 是已从源文件读取并确认轴顺序的三维数组
from pathlib import Path
import numpy as np
Path("assets").mkdir(exist_ok=True)
assert cube.shape == (2517, 2335, 128)
np.save("assets/scene.npy", cube, allow_pickle=False)
```

### 从 Chikusei 创建训练样本

```bash
python prepare_chikusei.py --scene assets/scene.npy --count 8 --out runs/input.npz
```

按 [坐标清单](pipeline/chikusei_128_coordinates_20260930.json) 取前 8 个训练窗口，在训练像素上用最远点法选出 5 条光谱，再用投影梯度法估算各窗口丰度。第一个开发窗口只提供基础丰度图。因此这条路径测试给定基础丰度后的细节生成。论文的基础丰度由另一个生成网络产生。

### 已有丰度与端元时

先创建 runs 目录。可以跳过上面的影像转换，直接保存以下三个数组。各数组中 5 个分量的顺序必须一致，丰度非负且逐像素和为 1。

| 键 | 形状 | 含义 |
| --- | --- | --- |
| train | N × 5 × 128 × 128 | 训练丰度图 |
| base | 1 × 5 × 128 × 128 | 生成时的基础丰度 |
| endmembers | 5 × B | 每行一条光谱，B 为波段数 |

```python
np.savez("runs/input.npz", train=train, base=base, endmembers=endmembers)
```

## 3. 训练、生成与评价

以下命令使用上一步生成的 `runs/input.npz`。不要省略 `--input`，否则会生成合成样本。

```bash
python run.py prepare --run runs/chikusei --input runs/input.npz
python run.py train --run runs/chikusei --steps 8 --seed 17
python run.py generate --run runs/chikusei --seed 17
python run.py evaluate --run runs/chikusei
python -c "import numpy as np; f=np.load('runs/chikusei/generated.npz'); print({k:f[k].shape for k in f.files})"
```

[kernels.py](kernels.py) 从原始 P39、P40 和丰度投影脚本中独立取出 Haar 分解、重建、条件 U-Net 和投影函数。快速版把基础通道数缩到 16，采用噪声均方误差和 20 步确定性采样，省略原训练的 EMA、数据增强及梯度损失。

生成文件中 `detail` 是 5 × 64 × 64 残差，`abundance` 是 128 × 128 × 5 丰度，`cube` 是 128 × 128 × B 光谱图。检查 `minimum_abundance` 非负、`max_sum_error` 与 `decoding_error` 接近零。`mean_abundance_change` 衡量平均改变量，数值大小本身不能反映生成质量。

## 4. 论文实验与复现范围

下列命令设置历史脚本的模块搜索路径，只在当前终端生效。请按操作系统选择一行。

```powershell
$env:PYTHONPATH=".;pipeline;support;support/hsi_research_v2"
```

```bash
export PYTHONPATH=".:pipeline:support:support/hsi_research_v2"
```

### 数据和环境

历史流程在 [pipeline](pipeline/) 中。将项目根目录、pipeline、support、support/hsi_research_v2 加入 PYTHONPATH。原配置使用 Chikusei 128 波段场景。仓库提供了去掉本机路径和无关字段的 [划分清单](pipeline/split.json)，其中 train 和 development 分别列出 187 和 9 个 256 × 256 窗口左上角坐标，source.sha256 对应原始压缩包，test_accessed 为假。之后使用 805 个 128 × 128 训练窗口和 36 个开发窗口。不能用快速版的 8 个窗口替代。

以下为原始脚本调用顺序。各阶段校验前置结果、实验决策及文件哈希，部分阶段需要另外提供存档。不要跳过这些检查。

```bash
python pipeline/chikusei_5e_representation_preflight.py
python pipeline/chikusei_5e_affine_preflight.py
python pipeline/chikusei_4d_targets.py
python pipeline/chikusei_4d_projection_review.py
python pipeline/chikusei_layout_codebook_preflight.py
python pipeline/chikusei_global_token_prior_train.py pilot
python pipeline/chikusei_global_token_prior_train.py train
```

前三步在训练区拟合端元及归一化参数，生成 `chikusei_4d_targets_batched_20260930/targets.pt`。码本和自回归模型负责生成粗布局。基础丰度细化网络的训练按下列阶段继续。

```bash
python pipeline/chikusei_train_stability.py
python pipeline/chikusei_train_stage2.py
python pipeline/chikusei_train_continue.py --protocol chikusei_train_8k_protocol_20260930.json --out chikusei_train_8k_20260930
python pipeline/chikusei_train_continue.py --protocol chikusei_train_20k_protocol_20260930.json --out chikusei_train_20k_20260930
```

8k 与 20k 的原实验配置分别记录了前期生成结果和人工审查文件，继续训练时实际加载上一阶段的 complete.json、检查点和训练目标，详见 [8k 配置](pipeline/chikusei_train_8k_protocol_20260930.json) 与 [20k 配置](pipeline/chikusei_train_20k_protocol_20260930.json)。基础采样沿用码本、3000 步布局权重和 12800 步细化权重，文件名见 [两阶段采样配置](pipeline/chikusei_two_stage_n64_protocol_20260930.json)。

### 细节训练、生成与消融

```bash
python pipeline/chikusei_strict_n64_confirm.py
python pipeline/psprd_p39_a64_haar_tangent_audit.py
python pipeline/psprd_p40_a64_haar_diffusion_train.py
python pipeline/psprd_p41_a64_ddpm_sampler_review.py
python pipeline/psprd_p46_base_preserving_a64_graft.py
python pipeline/psprd_p119_p46_independent_n64.py
```

P39 检查零和子空间中的细节表示。P40 按 [训练配置](pipeline/psprd_p40_a64_haar_diffusion_protocol_20261002.json) 训练 3000 步，批量 8，学习率 0.0002，扩散时间步 1000。P41 检查采样。P46 读取基础隐变量和细节权重，先减去插值低频项，再放大残差并乘 0.5。P119 为独立样本检查。

要判断残差的贡献，固定基础场景和端元，对比融合前后的结果，见 [配对分析](experiments/P46_residual_attribution_20261018.py)。Pavia Centre 的历史评分入口为 [Pavia 评分](experiments/P46_pavia_score64_20261029.py)，依赖原始参考特征和生成样本，不能直接复用 Chikusei 的端元。

**尚未公开**原始影像、人工审查记录、冻结权重、分场景缓存和完整对比样本。因此当前可以单独跑通细节分支和解码，不能仅凭此仓库重建原无条件生成链的全部论文数值。

## 5. 实测范围

Windows，Python 3.11、PyTorch 2.5.1、NumPy 2.0.1。合成输入与本地 Chikusei 输入均在 CPU 上执行了准备、训练、生成、评价。使用 8 个训练图块和 1 张开发区基础丰度图完成 8 步更新。实测最大丰度和偏差约 9.54 × 10⁻⁷，最低丰度为 0。未从空环境重新训练论文全部模型。

## 6. 排错

- `Expected exactly these arrays` 表示 NPZ 字段不符。用 `np.load(path).files` 检查，数组应为有限数值，不能使用对象数组。
- `Data and checkpoint belong to different runs` 表示数据文件与训练记录不一致，请恢复原始输入或另开目录训练。
- 历史脚本会在导入时读取文件，有的还会启动实验。先核对脚本顶部的路径常量、配置和输出位置。`requirements-research.txt` 仅列出历史代码常见依赖，第三方基线应分别配置环境。历史脚本中的路径指向原实验目录结构，需按自己机器上的实际位置调整。
- 清单 SHA256SUMS 覆盖本次发布的源码、配置和说明，不包含用户生成的结果。Linux 可用 `sha256sum -c SHA256SUMS` 校验。
