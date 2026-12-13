# Kaggle 训练代码

仓库根目录的 LViT_QaTa.ipynb 内置本目录源文件。在 Kaggle 开启网络和 GPU 后导入 Notebook 并按顺序运行。依赖锁定为 Linux x86_64、Python 3.12、PyTorch 2.5.1 与 CUDA 12.4。运行中保存的权重、样本及结果属于当前会话，续跑时使用同一版本导出的私有恢复包。

训练与评价设置见 protocol.json 和 evaluation_protocol.json。来源与课程实现见 SOURCE_MAP.md。公开版本的患者重采样种子固定为 20261209。
