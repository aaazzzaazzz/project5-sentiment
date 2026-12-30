# 实验五 · 图文多模态情感分析

根据配对的社交媒体文本和图片，预测 `negative`、`neutral`、`positive` 三类情感。最终模型用 TF-IDF 和 VADER 表示文本，用冻结的 ViT-B/32 表示图像。两种特征等权融合后，训练三输出岭回归分类器。

## 从课程压缩包复现

使用 64 位 Python 3.12。实测环境为 Windows、Python 3.12.7、PyTorch 2.7.1 + CUDA 11.8、RTX 4060 Laptop 8 GB。没有 CUDA 时自动使用 CPU。建议新建虚拟环境，避免共享环境中 NumPy、PyArrow 和旧 pandas 的二进制冲突。

在项目根目录执行下列命令。把课程提供的原始 `project5.zip` 放在项目上一级，或替换命令中的路径。程序直接读取 ZIP 内的 `project5/train.txt`、`project5/test_without_label.txt` 和 `project5/data/{guid}.txt/.jpg`。请勿将数据提交到仓库。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_pipeline
.\.venv\Scripts\python.exe run.py "../project5.zip"
```

Linux 或 macOS 将上面的解释器路径换成 `.venv/bin/python`，创建环境时使用 `python3.12`。若要复现 CUDA 11.8 环境，在安装 requirements 之前先在虚拟环境中执行以下命令。

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

首次提取图像特征需要联网获取 [TorchVision 官方权重](https://download.pytorch.org/models/vit_b_32-d86f8d99.pth)。离线时可预先放入默认的 `~/.cache/torch/hub/checkpoints/`。如果显存不足，先用 `python vision.py "../project5.zip" --batch-size 8`，再运行 `python run.py "../project5.zip" --reuse-vision`。仅在数据及图像编码器未改变时复用缓存。下述分步命令均使用已激活虚拟环境的 Python。

## 代码结构和执行顺序

| 文件 | 作用 |
| --- | --- |
| run.py | 依次执行数据检查、视觉编码、搜索、四折复核、验证和预测检查 |
| dataset.py | 按清单读取 UTF-8 或 GB18030 文本，检查 guid 唯一性与文件配对 |
| vision.py | 提取中心裁剪及与水平翻转平均的两组 768 维特征，记录图片摘要 |
| split.py | 合并相同文本或相同图片关联的样本，实施分层分组划分 |
| features.py、ridge.py | 构造图文核矩阵，求解岭回归并根据类别频率校正决策 |
| baseline.py | 单独复现单模态网格搜索，主流程也会调用其函数 |
| fusion.py、crossvalidate.py | 比较三种融合方式，并在训练池上复核各自的候选配置 |
| evaluate.py | 验证、重训消融、推理遮蔽、全量拟合及导出 |
| verify.py、test_pipeline.py | 检查真实输出和分组，另提供无需课程数据的单元测试 |

```bash
python dataset.py "../project5.zip"
python vision.py "../project5.zip"
python fusion.py "../project5.zip"
python crossvalidate.py "../project5.zip"
python evaluate.py "../project5.zip"
python verify.py "../project5.zip"
```

- `outputs/vision.npz` 保存视觉缓存。单独运行 `python baseline.py "../project5.zip"` 可得到 `outputs/baseline.json`。
- `outputs/grid.json` 和 `config.json` 记录调参结果。`folds.json` 和 `final.json` 记录每折分数与最终配置。
- `outputs/metrics.json` 包含验证指标、各类别报告和混淆矩阵，行是真值，列是预测，类别顺序为 negative、neutral、positive。`validation.csv` 可逐项检查错误。
- `outputs/test.txt` 是最终结果。保持清单中的表头、顺序与换行，只替换 null。公开仓库不含原始数据、逐样本预测或权重。

## 如何选择模型

4,000 条训练记录组成 3,840 组。外层 StratifiedGroupKFold 取五折的第一折作验证（种子 42，800 条）。内层四折的第一折作初次调参（种子 43，2,400 条拟合、800 条调参）。每次只用当前拟合集学习词表、IDF、图像均值和类别先验。冻结的 ViT 只做逐图前向计算。

1. 比较词特征、词与字符特征、再加 VADER 的特征，以及中心裁剪与翻转平均两种图像表示。每种设置都搜索正则系数 α ∈ {0.1, 0.5, 2} 与频率校正指数 β ∈ {0, 0.25, 0.5, 0.75, 1}。各类得分除以相应先验的 β 次幂后取最大值。
2. 固定两侧表示，搜索文本权重 w ∈ {0.25, 0.5, 0.75}。早期融合用加权和核，后期融合用两分支得分的加权和，交互核在早期融合上增加 0.5 倍图文核逐元素乘积。目标为准确率和宏平均 F1 的算术平均。
3. 单次调参选出交互核。观察到留出集排名变化后，增加训练池内的四折复核。三组候选参数保持不变，早期融合、后期融合、交互核的均分依次为 0.6386、0.6345、0.6308。采用早期融合，w=0.5、α=2、β=0.5。第一折参与过调参，四折均值用于选型。留出集参与了诊断，结果应视为探索性验证。
4. 用 3,200 条重训后验证。按相同配置用全部 4,000 条有标签数据重新拟合，预测 511 条无标签记录。不同硬件的浮点计算可能产生细微差异。

## 验证结果

| 方法 | 准确率 | 宏平均 F1 |
| --- | ---: | ---: |
| 多数类 | 59.75% | 0.2493 |
| 单独调参的文本模型 | 70.25% | 0.5323 |
| 单独调参的图像模型 | 62.50% | 0.4972 |
| 早期融合，仅保留文本重训 | 69.88% | 0.5749 |
| 早期融合，仅保留图像重训 | 60.75% | 0.5179 |
| 早期融合，推理仅输入文本 | 70.25% | 0.5463 |
| 早期融合，推理仅输入图像 | 57.88% | 0.4982 |
| **早期融合，完整图文** | **72.88%** | **0.6339** |
| 后期融合 | 73.50% | 0.6256 |
| 图文交互核 | 69.38% | 0.6032 |

重训消融保留剩余分支的原权重和分类超参数。遮蔽只将缺失模态的查询特征置零，保留完整模型的训练核。中性类别召回为 32/84，是主要改进方向。测试标签未知，表中均为验证结果。

## 论文和实现参考

- Dosovitskiy 等，[An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)，ICLR 2021。图像编码使用 [pytorch/vision](https://github.com/pytorch/vision) 中的 ViT-B/32。
- Hutto 与 Gilbert，[VADER](https://doi.org/10.1609/icwsm.v8i1.14550)，ICWSM 2014。情感分数由 [cjhutto/vaderSentiment](https://github.com/cjhutto/vaderSentiment) 计算。
- Gönen 与 Alpaydın，[Multiple Kernel Learning Algorithms](https://www.jmlr.org/papers/v12/gonen11a.html)，JMLR 2011。参考多核组合思路，本实验用离散网格选择权重。
- [scikit-learn](https://github.com/scikit-learn/scikit-learn) 用于向量化、分组划分与评价。[SciPy](https://github.com/scipy/scipy) 用于线性方程求解。

代码编写、实验运行与文档整理使用了 OpenAI Codex 辅助。
