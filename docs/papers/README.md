# 近期论文方法在本地多模态模型上的迁移实验

> 本页保留原实验配置。IAU-FOA-2、MPC-CLIP 和 V-Align 的数据仅代表这些变体。新增的三个作者代码版本见[方法说明](../methods.md)。

[平台入口](http://jiang6000_8.xungejiang.com:8765/#papers) · [页面截图](reproduction.png) · [CIFAR-10 明细](cifar10.csv) · [Imagenette 明细](imagenette.csv) · [运行配置与耗时](configs.json)

## 选型依据及复现边界

以本地可执行的有界图像扰动、无需重训、能保留处理后像素并对同一张图重复判分为筛选条件。以下为近期可获取实现的选样，未按跨论文成功率排名。

|方法|实现来源|本地配置与限制|
|---|---|---|
|[IAU-FOA](https://arxiv.org/abs/2610.06977)，2026 年 10 月|[作者实现](https://github.com/jiaxiaojunQAQ/IAU-FOA)，[文件散列](../iau.sha256)|IAU-FOA-2 运行上游入口，保留五级亮度与白平衡增广、自适应非平衡最优传输、10 个聚类中心。五个代理缩至 B/16、B/32，迭代 300 步缩至 20 步。为兼容 PyTorch 2.8，在临时副本中将 k-means 单元素簇的标量索引改成一维索引。|
|[MPCAttack](https://arxiv.org/abs/2603.04846)，2026 年 3 月|参考[作者代码](https://github.com/LiYuanBoJNU/MPCAttack)的图像对比损失及动量更新|MPC-CLIP 只保留 B/32 图像分支，正例权重 2，温度 0.2，动量 0.9。去掉描述文本、InternVL 和 DINOv2 分支，属于消融，不能用于评价原版多范式协作效果。|
|[CSR](https://github.com/Summu77/CSR)，ICML 2026|[作者实现](https://github.com/Summu77/CSR/blob/a5009cc02f1c7ec8a554a12e77cd1f171a0d60ce/csr/defense/csr.py)|高斯低通半径 40，相似度小于 0.85 时校正 3 步，步长 2/255，预算 4/255。|
|[TTC](https://arxiv.org/abs/2503.03613)，CVPR 2025|采用 [CSR 仓库适配版](https://github.com/Summu77/CSR/blob/a5009cc02f1c7ec8a554a12e77cd1f171a0d60ce/csr/defense/ttc.py)作为较早的对照|在 CLIP 归一化空间中估计稳定性，阈值 0.3，β 为 2，3 步。TTC 的内部标记并不表示图像是否变化，平台以实际像素比较为准。|

两个防御模块使用 CLIP B/32，将处理后的图片量化为 PNG，交给两个 Qwen 模型。评测的是跨模型预处理效果，原始 CLIP 零样本分类实验没有照搬。每种防御都重新评估原图、目标图和生成图。两模型共用缓存，TTC 种子按输入次序固定。命中要求回答与指定类别匹配，原图或目标图答错的配对排除。防御前后比较仅使用共同有效的配对。

## 复查

准备环境后执行 `./.venv/bin/python scripts/setup.py --fetch` 获取依赖。IAU-FOA 仅下载入口、配置与必要源码，和仓库记录的 SHA-256 不符时停止。平台「论文复现」可载入 Imagenette 方案，在「批量评测」确认参数并提交。CIFAR-10 方案改为 25 对并取消 IAU-FOA-2。两组均使用预算 16/255、迭代方法步长 1/255、20 步、种子 2023。AnyAttack 仅执行一次前向。

```bash
./lab/local.sh audit_study.py ../data/studies/20261228-044447-18d4eb7d
./lab/local.sh audit_study.py ../data/studies/20261228-044558-c07c542d
```

## 本地结果

同一批图片由 Qwen2.5-VL-3B-Instruct 和 Qwen3-VL-2B-Instruct 分别作答。共生成 115 张图，进行 1,480 次分类，其中包括对原图和目标图的 560 次分类。920 条生成图判定、370 张预处理图的文件摘要和变更标志通过审计。保留 [IAU-FOA 首末步日志](iau-steps.log.txt)、[CIFAR-10 处理清单](cifar10-defenses.json)和 [Imagenette 处理清单](imagenette-defenses.json)。

|Imagenette 未处理|Qwen2.5 命中|Qwen3 命中|平均 SSIM|
|---|---:|---:|---:|
|IAU-FOA-2|2/10|2/10|0.891|
|MPC-CLIP|1/10|2/10|0.591|
|MI-FGSM|0/10|1/10|0.651|
|AnyAttack|3/10|3/10|0.640|

IAU-FOA-2 在两个模型均命中鱼→狗与链锯→教堂，AnyAttack 还命中高尔夫球→降落伞。前者在该组有更高的平均结构相似度。JPEG 质量 75 使前者在两模型均降至 1/10。CSR 对该方法的十张图都未触发处理。TTC 处理后两模型分别命中 1/10、2/10。

|CIFAR-10 未处理|Qwen2.5 命中|Qwen3 命中|
|---|---:|---:|
|MPC-CLIP|4/23|4/23|
|MI-FGSM|2/23|1/23|
|AnyAttack|14/23|16/23|

CSR 改变了 CIFAR-10 上 24/25 张 AnyAttack 图片，两个模型分别变为 16/23 和 16/23。Imagenette 上它改变了全部十张 AnyAttack 图片，命中均由 3/10 降到 2/10。TTC 对 CIFAR-10 的 AnyAttack 样本，在共同有效的配对上分别由 14/23 降至 13/23、由 16/22 保持在 16/22。改变像素不保证降低命中。十选一提示、固定样本和种子、不同原始分辨率以及缩短的步数均限制结论，不能据此判定跨数据集的稳定排名。
