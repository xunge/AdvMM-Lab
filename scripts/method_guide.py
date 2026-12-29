"""Render the same method and paper descriptions the two experiment forms consume."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "lab"))
from attacks.catalog import CATALOG, PAPERS, reference  # noqa: E402


def guide():
    yield """# 方法说明与原论文数据集

平台把实验分为选择方法、准备图像对、生成扰动、评估回答四步。单样本和批量共享生成器。对照实验可固定同一对图像、扰动上限与评估模型，只改变生成方法。

## 生成原理

设原图为 x，目标图为 t，输出为 x + δ。生成器将输出限制在合法像素范围，每个通道的改变量不超过 ε/255。特征对齐方法使用代理编码器衡量输出图与目标图是否接近。随机对照只使用原图。预训练生成器直接预测扰动，迭代方法则在每次更新后重新约束扰动。最终由独立的视觉语言模型回答分类问题。

|分组|平台方法|实现标记|方法描述|本地实现范围|参考论文|
|---|---|---|---|---|---|"""
    for m in CATALOG.values():
        link = f"[{m['paper']}]({m['url']})" if m["url"] else "无"
        yield f"|{m['group']}|{m['name']}|{m['implementation']}|{m['description']}|{m['scope']}|{link}|"
    yield """
## 作者代码与本地调整

- [IAU-FOA](https://github.com/jiaxiaojunQAQ/IAU-FOA) 与 [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack/tree/7b195a5bcbaeaf1e8534d101199810a2782caad3) 使用五个代理。DINOv2 权重位于 /home/jiang/share/model/dinov2-base，文件摘要见 [dino.sha256](dino.sha256)。MPCAttack 的固定迭代次数改由平台参数指定。为减少 GPU 反向传播的数值差异，启用确定性算法，随机裁剪与缩放放到 CPU 上执行，梯度仍传回 GPU。
- [V-Attack](https://github.com/Summu77/V-Attack/tree/22a99e186b49b4d6d5f98e8069554a3dd8c5de04) 从样本配对中读取类别文本，建议使用英文标签。MPCAttack 和 V-Attack 的部分文本处理复用本地 CLIP B/32 分词器或处理器。
- 实现标记描述代码或权重来源。对比论文报告的指标时，还需核对数据集、步数、提示词和判分规则。

## 防御方法

CSR 比较图像和低通参考图的特征，低于阈值时校正像素。TTC 根据图像在加噪前后的特征稳定性选择更新方案。两者在批量评测中作用于原图、目标图和生成图，比较时仅保留处理前后均通过基线的配对。[实现参数与结果](papers/README.md)。

## 原论文数据集

同一篇论文的多个本地变体合并列出。表内为论文使用的主要训练或评测数据，平台预置的四个测试集另见[本地配对说明](benchmark/README.md)。

|论文入口|对应平台方法|数据集及用途|
|---|---|---|"""
    for paper in PAPERS:
        m = reference(paper)
        names = "、".join(x["name"] for x in CATALOG.values() if x["paper"] == paper) or paper
        yield f"|[{paper}]({m['url']})|{names}|{m['datasets']}|"
    yield """
## 两个入口的约定

- 方法目录由 `lab/attacks/catalog.py` 维护。两个表单都从同一目录构建，后端用 `GenerationConfig` 校验方法名和公共参数。生成接口为 `lab/attacks/generation.py` 中的 `generate_block`，输入包含图像、配对顺序、配置、方法名和预算，按原顺序返回 RGB 图像。
- 单样本传入一个预算与评估模型，批量可以遍历预算和模型。两端都接受 steps、alpha、decay、clusters、seed、backbone。聚类数仅作用于 FOA-single。AnyAttack-mini 限用 B/32。作者实现与 IAU-FOA-2 使用各自代理配置。随机噪声、FGSM 与两个解码器忽略迭代步数。
- 新评测的本地随机方法从给定种子开始，后续按配对序号递增。旧批量记录可选择首对加一。作者入口保留各自的随机流程。并行浮点计算可能使多图批次与单张结果略有差异。
- 原图和目标图均分类正确才能计入定向命中率。单样本默认为两个候选类别加其他，批量用对应测试集十选一。同图可比较生成结果，比较命中率还需统一提示和判定条件。"""


if __name__ == "__main__":
    (root / "docs/methods.md").write_text("\n".join(guide()) + "\n")
