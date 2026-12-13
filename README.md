# 深度学习与医学影像——基于病例描述的胸片感染区域分割

在 QaTa-COV19 胸片上，模型看到具体病例的文字描述后，能把感染区域画得更准吗？

这项课程实验只改变 LViT 接收的文本。固定句组对所有胸片输入 `A chest X-ray image.`，病例描述组输入与胸片匹配的英文描述，内容包括感染侧别、病灶数量和所在肺区。训练、验证与测试遵循同一规则，两组均保留文本分支。这个设计可以比较病例信息的作用。文本来自 LViT 团队提供的结构化标注。

## 主要结果

测试集含 474 位患者的 2,113 张胸片。每个种子先对所有测试图像取平均，再报告三个训练种子的均值和样本标准差。表中 DSC、IoU 越高越好，95HD 和 ASD 越低越好，距离单位为 224 × 224 网格上的像素。

| 实验 | 输入 | DSC ↑ | IoU ↑ | 95HD ↓ | ASD ↓ |
|---|---|---:|---:|---:|---:|
| Kaggle 主实验 | 固定句 | 0.7677 ± 0.0025 | 0.6666 ± 0.0041 | 33.19 ± 0.10 | 10.39 ± 0.45 |
| Kaggle 主实验 | 病例描述 | 0.8222 ± 0.0019 | 0.7315 ± 0.0023 | 17.77 ± 0.03 | 5.50 ± 0.13 |
| RTX 3050 Ti 复验 | 固定句 | 0.7688 ± 0.0038 | 0.6665 ± 0.0069 | 32.62 ± 0.90 | 9.93 ± 0.18 |
| RTX 3050 Ti 复验 | 病例描述 | 0.8212 ± 0.0034 | 0.7304 ± 0.0039 | 17.22 ± 0.07 | 5.35 ± 0.20 |

加入病例描述后，Kaggle 主实验的 DSC 平均提高 5.45 个百分点，复验提高 5.24 个百分点。两次实验使用相同的数据划分，独立训练和选模。仓库提供 [12 次正式训练的汇总得分](results/runs.csv)，不含胸片、逐例记录或模型权重。

## 快速检查

在仓库根目录运行以下命令。第一条只依赖 Python 3.11 或更高版本的标准库。它从 12 行汇总数据复算上表，核对 Notebook 中的代码与可读源码是否一致。

```sh
python verify.py
```

如需重新训练，在 Kaggle 导入 [LViT_QaTa.ipynb](LViT_QaTa.ipynb)，启用 Internet 并选择 GPU，建议两张 T4。点击 Run All 后，Notebook 会创建独立的 Python 3.12 环境，核对依赖与下载文件，再执行数据准备、预实验、训练和评估。单卡时两种输入按顺序训练。数据与预训练权重按各自来源的使用条件获取，需保留足够的运行时间和临时存储空间。

- **训练与选模**　训练集 5,741 张，验证集 1,403 张，测试集 2,113 张，排除与测试图像近重复的 1 张。先做 4 次学习率预实验，再以 17、29、43 三个随机种子各训练两组。以验证集分组 DSC 选模，全部模型冻结后运行测试。
- **续跑**　每次会话的默认预算为 8 小时，由 `SESSION_HOURS` 设置。若状态为 `paused`，保存输出，在下一次会话中将该版本的 Notebook Outputs 添加为输入，继续运行同一版 Notebook。恢复文件包含训练状态及逐例数据，请保存在私人空间，且只加载自己生成的可信文件。
- **查看结果**　当状态为 `complete` 时，在输出目录 `lvit_full/analysis-output/` 查看 `per_run.csv`、`summary.csv` 和 `statistics.json`。重新训练会生成独立结果。不同版本的恢复文件有各自的源码摘要，不能混用。
- **复核报告中的选例规则**　在装有 NumPy、Pandas 的环境中运行 `python cases.py /path/to/lvit_full_resume.zip`。脚本以种子 17 的测试得分为输入，给出图 4 的三个示例索引和 DSC。训练默认输出保留原方案的分位数示例，报告插图另外筛选了轮廓较清楚的示例。两种方法均保留得分下降的病例，汇总指标使用完整测试集。

## 代码导读

| 环节 | 实现 |
|---|---|
| 数据下载、文件核对与划分 | [network_prepare.py](experiment/network_prepare.py)、[prepare.py](experiment/prepare.py) |
| 冻结 BERT 与病例描述编码 | [encode_text.py](experiment/encode_text.py) |
| LViT 适配、损失与训练 | [model.py](experiment/model.py)、[train.py](experiment/train.py) |
| 队列、暂停与恢复 | [cloud_pipeline.py](experiment/cloud_pipeline.py)、[archive_io.py](experiment/archive_io.py) |
| 测试、指标与统计 | [evaluate.py](experiment/evaluate.py)、[metrics.py](experiment/metrics.py)、[analyse.py](experiment/analyse.py) |
| 实验设置与来源 | [protocol.json](experiment/protocol.json)、[SOURCE_MAP.md](experiment/SOURCE_MAP.md) |

公开版使用独立的患者重采样随机种子 20261209。患者重采样用于估计区间，公开版重算的区间端点可能与报告略有不同。数据划分、三个训练种子、模型、损失及逐图评分规则均与主实验一致。报告的原始统计记录保存在课程复现包中。

## 来源与贡献

- **模型**　Li 等的 [LViT 论文](https://doi.org/10.1109/TMI.2023.3291719) 及 [官方代码](https://github.com/HUANGLIZI/LViT/tree/ba90775ead37d6f445f65ce83d1a0be64157f76f)。原网络代码保留 [MIT 许可证](experiment/reference_sources/lvit/LICENSE)。
- **数据**　[QaTa-COV19 研究](https://doi.org/10.1007/s13755-021-00146-8)、[图像与掩膜镜像](https://huggingface.co/datasets/TahaKoleilat/MedCLIPSeg)、[LViT 作者配套文本](https://drive.google.com/drive/folders/1BjkeVIYwiV4d94AMDZfBtIk_7MNIb2AH)。
- **文本编码器**　[Google BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)。
- **课程工作**　设计同架构文本对照，完成图文配对与分组、模型适配、Kaggle 训练与恢复、跨平台复验、统计和病例分析。OpenAI Codex 辅助编程、核验和写作。
