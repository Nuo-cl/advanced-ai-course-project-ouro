# Adapting Knowledge Editing Methods to Looped Language Models

本仓库是 Ouro-1.4B 知识编辑课程实验的独立实现。直接把 MEMIT 和 AlphaEdit 的激活目标与拟合键放在第一轮，模型有时能答对原问，换一种表述就无法生成目标答案。这里用同一组事实比较首轮直接迁移和面向共享权重的循环适配。

## 方法与主要结果

每层的四次访问共用同一个输出投影。直接迁移在第一次访问 L3 时确定终点，按剩余层数分摊残差，用每层第一轮的键拟合。适配迁移在每一层的四次访问注入同一向量，用四轮不同的键共同求解一次更新，写入后在当前模型上重搜剩余层的目标。两者均在第四轮读出答案，编辑 L1、L2、L3，层从零编号。

在 CounterFact 中选取原模型能够在原问上逐词元正确回忆的 200 条事实，覆盖 25 种关系。单条编辑的百分比如下。

| 求解器 | 迁移 | 原问生成 GEN | 改写生成 PGEN | 邻域旧答案偏好 NS |
| --- | --- | ---: | ---: | ---: |
| MEMIT | 直接 | 48.50 | 26.50 | 86.08 |
| MEMIT | 适配 | 100.00 | 73.75 | 72.46 |
| AlphaEdit | 直接 | 91.00 | 41.25 | 87.18 |
| AlphaEdit | 适配 | 100.00 | 69.25 | 78.97 |

改写提示有 400 个。直接 MEMIT 在 97 条原问生成成功的事实中有 43 条两个改写均失败，直接 AlphaEdit 对应 74/182。适配改进了改写生成，也增加了邻域干扰。MEMIT 保持相同的保护项。AlphaEdit 还变更了投影秩和正则系数，比较反映完整配置的差异。评测集曾用于配置和基线选择。

## 在 CPU 上复核论文

需要 Python 3.10 或更新版本。以下命令在仓库根目录执行。首个脚本只依赖 NumPy，无需下载模型或数据集。

```sh
python -m pip install -r requirements.txt
python reproduce_checks.py
```

输出为 JSON。脚本先校验主表与逐批指标的一致性，再复算原问命中子集、各轮偏好差距、配对区间、改写偏好与生成交叉表及邻域指标。配对重抽样采用 10,000 次、种子 20261101。每批十条时重抽整批，每批百条时仅报告两批观测。原始数据与统计口径见 [数据说明](data/README.md)。

可选绘图需要 Matplotlib 与 Times New Roman 字体。若字体安装在自定义位置，可将环境变量 `TIMES_NEW_ROMAN` 指向对应的字体文件。

```sh
python -m pip install "matplotlib>=3.7"
python prepare_assets.py
```

四张矢量图输出到 `figures/`，主表与保持指标的 LaTeX 数据行输出到 `tables/`。

## 运行编辑

[编辑流程](ouro_edit/edit.py)与[矩阵求解](ouro_edit/solvers.py)是从课程实验中单独整理的参考实现。可在 CPU 上用微型循环网络验证四种配置、注入位置、矩阵解和批次恢复。正式模型运行需要能够容纳模型、反向传播激活与二阶矩的设备。建议在独立环境中安装依赖，并使用匹配设备的 PyTorch 构建。

```sh
python -m pip install -r requirements-model.txt
python -m unittest discover -s tests -v
python -m ouro_edit.run --help
```

模型运行使用以下本地输入。路径可按实际情况替换。

1. [ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) 的基础检查点，含 fast tokenizer、模型定义和 safetensors。检查点含自定义 Python 代码。阅读并信任本地模型目录后再使用 `--trust-model-code`。加载器只读本地文件。
2. [CounterFact](https://rome.baulab.info/data/dsets/counterfact.json) 原始 JSON 数组。脚本按 `case_id` 读取已选的 200 条，使用固定批次和邻域排除清单。
3. [英文 Wikipedia 20220301.en](https://huggingface.co/datasets/legacy-datasets/wikipedia) 的 JSONL 文件，每行至少有 `id` 和 `text`。可只导出 [文档清单](data/wiki_documents.csv) 中的 1,000 个 ID，脚本会恢复固定顺序。800 篇作为参考池，另外 200 篇用于通用文本评估。模型权重和语料正文均由运行者本地提供。

第一次运行先收集 50,000 个词元位置的逐轮参考键二阶矩。然后在一批事实上求解和评测。下面的例子只运行编号 0 的一批，输出路径必须尚未存在。

```sh
python -m ouro_edit.run moments --model /models/Ouro-1.4B --trust-model-code --wiki /data/wiki.jsonl --moments outputs/moments.pt
python -m ouro_edit.run edit --model /models/Ouro-1.4B --trust-model-code --moments outputs/moments.pt --counterfact /data/counterfact.json --solver memit --transfer adapted --batch-size 1 --index 0 --output outputs/memit-adapted-1-0.json
```

| 参数 | 取值 |
| --- | --- |
| `--solver` | `memit` 或 `alphaedit` |
| `--transfer` | `direct` 或 `adapted` |
| `--batch-size` | 1、10 或 100 |
| `--index` | 按批量分别为 0–199、0–19、0–1 |
| `--wiki` | 求解时可选。传入后额外计算通用文本 KL、Top-1 和 ΔNLL |
| `--device` | 默认 `cuda` |

每次运行仅编辑指定批次，退出时恢复权重。将两个求解器、两种策略和三种批量分别遍历可覆盖全部 888 个独立编辑模型。每条事实返回四轮改写分差、生成命中与邻域指标。单次运行不依赖其他批次保存的激活。

## 复现范围

发布的数字来自原实验。此实现保留目标搜索、拟合、参考统计和主指标计算，将原来的多机调度和中间缓存简化为单批入口。沿用已选的 L1–L3 和已记录的 GPT-2 XL 能量校准常数。不同硬件、算子、分词器版本和缓存策略可能造成数值差异。全规模重跑与离线复核是两种不同的验证。

## 参考资料

- [ROME 与 CounterFact](https://arxiv.org/abs/2202.05262)
- [MEMIT](https://arxiv.org/abs/2210.07229)
- [AlphaEdit](https://openreview.net/forum?id=HvSytvg3Jh) 和[作者的 GPT-2 XL 配置](https://github.com/jianghoucheng/AlphaEdit/blob/main/hparams/AlphaEdit/gpt2-xl.json)
- [Ouro](https://arxiv.org/abs/2510.25741) 和[模型接口](https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/modeling_ouro.py)
