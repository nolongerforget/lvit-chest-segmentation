# 实现与来源

LViT 论文见 [IEEE TMI](https://doi.org/10.1109/TMI.2023.3291719)。网络来自 [HUANGLIZI/LViT](https://github.com/HUANGLIZI/LViT/tree/ba90775ead37d6f445f65ce83d1a0be64157f76f)，保留原始 MIT 许可和版权声明。reference_sources/lvit/nets 下是按原样保留的作者文件。模型实际使用 LViT.py、Vit.py 和 pixlevel.py。

## 课程实验的改动

- model.py 继承作者网络，将首级文本投影的输入长度从 10 调至 64。输出层返回 logits，使用加权二元交叉熵和软 Dice 损失。
- encode_text.py 使用冻结的 BERT-base-uncased，最长有效长度为 23 个词元。填充到 64 后对填充位置置零，提前缓存特征。
- prepare.py 按文件名配对，并依据已知患者编号和近重复图像重划开发集。训练时只做强度增强，保留方向信息。
- train.py 与 cloud_pipeline.py 负责同初始化的输入对照、验证选模、断点续训和冻结后测试。
- evaluate.py、metrics.py 和 analyse.py 计算区域重叠、边界距离以及患者分组统计。公开版本仅调整重采样随机种子和输出说明文字。切分、三个训练种子与损失函数保持原实验设置。

## 数据与权重

[图像与掩膜](https://huggingface.co/datasets/TahaKoleilat/MedCLIPSeg)、[LViT 作者标注](https://drive.google.com/drive/folders/1BjkeVIYwiV4d94AMDZfBtIk_7MNIb2AH) 和 [BERT](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) 在运行时按 online_assets.json 下载并核对。结构化描述包括感染侧别、病灶数和肺区。论文说明曾参照掩膜检查文本质量。
