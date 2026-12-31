# 快速检查

仅用于检查小模型运行环境。论文实验见 [README](README.md)。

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

