# 方法说明与原论文数据集

平台把实验分为选择方法、准备图像对、生成扰动、评估回答四步。单样本和批量共享生成器。对照实验可固定同一对图像、扰动上限与评估模型，只改变生成方法。

## 生成原理

设原图为 x，目标图为 t，输出为 x + δ。生成器将输出限制在合法像素范围，每个通道的改变量不超过 ε/255。特征对齐方法使用代理编码器衡量输出图与目标图是否接近。随机对照只使用原图。预训练生成器直接预测扰动，迭代方法则在每次更新后重新约束扰动。最终由独立的视觉语言模型回答分类问题。

|分组|平台方法|方法描述|本地实现范围|参考论文|
|---|---|---|---|---|
|论文方法|M-Attack|对原图做随机裁剪，让不同视角的全局视觉特征接近目标图。|作者代码，三编码器集成。|[M-Attack](https://arxiv.org/abs/2503.10635)|
|论文方法|FOA-Attack|除整体语义外，把图像块聚成局部区域，再用最优传输匹配区域分布。|作者代码，同时评价全局与局部匹配。|[FOA-Attack](https://papers.neurips.cc/paper_files/paper/2025/file/540a3bf4863672cdaebfed69fa2ce335-Paper-Conference.pdf)|
|论文方法|AnyAttack|从目标图提取特征，由预训练解码器一次生成可加到原图的噪声。|使用作者 coco_bi.pt 权重，不重新预训练。|[AnyAttack](https://arxiv.org/abs/2410.05346)|
|论文适配|IAU-FOA-2|在不同亮度和白平衡下对齐全局与局部特征，允许局部区域不完全匹配。|使用作者入口，原文五代理缩至 CLIP B/16 与 B/32。|[IAU-FOA](https://arxiv.org/abs/2610.06977)|
|论文适配|MPC-CLIP|比较当前图与原图、目标图的相似度，同时拉近目标、远离来源。|仅保留图像对比损失和动量更新，省略文本及其他代理。|[MPCAttack](https://arxiv.org/abs/2603.04846)|
|论文适配|V-Align|从注意力层提取值向量，寻找双向最近邻图像块并结合全局相似度。|参考 V-Attack 的局部特征消融，未用文本引导及自值增强。|[V-Attack](https://arxiv.org/abs/2511.20223)|
|梯度基线|FGSM|只计算一次梯度，按梯度符号和预算更新像素。|采用单个 CLIP 的图像余弦距离，原论文采用分类任务。|[FGSM](https://arxiv.org/abs/1412.6572)|
|梯度基线|PGD|在预算范围内随机初始化，每次更新后都将像素投影回允许范围。|采用单个 CLIP 的图像余弦距离，原论文采用分类任务。|[PGD](https://arxiv.org/abs/1706.06083)|
|梯度基线|MI-FGSM|累积归一化梯度的动量，减少各轮更新方向的波动。|采用单个 CLIP 的图像余弦距离，原论文采用分类任务。|[MI-FGSM](https://arxiv.org/abs/1710.06081)|
|迁移增强|DI-FGSM|随机缩放和补边，再计算不同输入视图下的梯度。|采用单个 CLIP 的图像余弦距离，原论文采用分类任务。|[DI-FGSM](https://arxiv.org/abs/1803.06978)|
|迁移增强|TI-FGSM|用高斯卷积平滑梯度，减轻位置变化对更新方向的影响。|采用单个 CLIP 的图像余弦距离，原论文采用分类任务。|[TI-FGSM](https://arxiv.org/abs/1904.02884)|
|迁移增强|NI-FGSM|先沿已有动量前瞻一步，再计算当前位置的更新方向。|采用单个 CLIP 的图像余弦距离，原论文采用分类任务。|[NI-FGSM](https://arxiv.org/abs/1908.06281)|
|迁移增强|BSR-CLIP|把图像分块打乱、旋转并汇总多视图梯度，保存时保留原图布局。|采用单个 CLIP 的图像余弦距离，原论文采用分类任务。|[BSR](https://arxiv.org/abs/2308.10299)|
|随机对照|Gaussian|向原图加入截断高斯噪声，观察随机变化对分类的影响。|标准差为预算的一半。生成时不用目标图，判分沿用同一目标。|无|
|简化实验|M-single|随机裁剪原图，只匹配一个编码器的全局特征。|本地消融，数据集栏对应参考论文。|[M-Attack](https://arxiv.org/abs/2503.10635)|
|简化实验|FOA-single|在全局匹配上增加图像块聚类，比较区域间的传输代价。|单编码器近似版，可调整聚类数。|[FOA-Attack](https://papers.neurips.cc/paper_files/paper/2025/file/540a3bf4863672cdaebfed69fa2ce335-Paper-Conference.pdf)|
|简化实验|AnyAttack-mini|用小型解码器将目标特征转换为像素扰动。|本地模型用合成纹理训练，仅适配 B/32。数据集栏对应参考论文。|[AnyAttack](https://arxiv.org/abs/2410.05346)|

## 防御方法

CSR 比较图像和低通参考图的特征，低于阈值时校正像素。TTC 根据图像在加噪前后的特征稳定性选择更新方案。两者在批量评测中作用于原图、目标图和生成图，比较时仅保留处理前后均通过基线的配对。[实现参数与结果](papers/README.md)。

## 原论文数据集

同一篇论文的多个本地变体合并列出。表内为论文使用的主要训练或评测数据，平台预置的四个测试集另见[本地配对说明](benchmark/README.md)。

|论文入口|对应平台方法|数据集及用途|
|---|---|---|
|[M-Attack](https://arxiv.org/abs/2503.10635)|M-Attack、M-single|主实验取 NIPS 2017 对抗竞赛集 100 张，附录扩至 1,000 张。描述任务用 ImageNet 原图和 COCO 2014 验证集目标图。|
|[FOA-Attack](https://papers.neurips.cc/paper_files/paper/2025/file/540a3bf4863672cdaebfed69fa2ce335-Paper-Conference.pdf)|FOA-Attack、FOA-single|NIPS 2017 原图 1,000 张，MS COCO 验证集目标图 1,000 张。|
|[AnyAttack](https://arxiv.org/abs/2410.05346)|AnyAttack、AnyAttack-mini|LAION-400M 用于自监督预训练。下游使用 MS COCO、Flickr30K 和 SNLI-VE，覆盖检索、描述和视觉蕴涵，每项任务取 1,000 张。|
|[IAU-FOA](https://arxiv.org/abs/2610.06977)|IAU-FOA-2|NIPS 2017 原图 1,000 张，定向实验从 MS COCO 验证集抽取 1,000 张目标图。|
|[MPCAttack](https://arxiv.org/abs/2603.04846)|MPC-CLIP|NIPS 2017 的 ImageNet 子集 1,000 张，Flickr30K 取 1,000 张及其描述，另用 MME 做是非问答。|
|[V-Attack](https://arxiv.org/abs/2511.20223)|V-Align|MS COCO 2017 验证集 300 张与 ImageNet 1,000 张，问答只使用 COCO。|
|[FGSM](https://arxiv.org/abs/1412.6572)|FGSM|MNIST、CIFAR-10 分类实验，另有 ImageNet 图像示例。|
|[PGD](https://arxiv.org/abs/1706.06083)|PGD|MNIST、CIFAR-10，用于评估鲁棒训练与分类攻击。|
|[MI-FGSM](https://arxiv.org/abs/1710.06081)|MI-FGSM|NIPS 2017 的 ImageNet 兼容数据集，1,000 张竞赛图像。|
|[DI-FGSM](https://arxiv.org/abs/1803.06978)|DI-FGSM|ImageNet 验证集中各参与模型均正确分类的 5,000 张图像。|
|[TI-FGSM](https://arxiv.org/abs/1904.02884)|TI-FGSM|NIPS 2017 的 ImageNet 兼容数据集，1,000 张图像。|
|[NI-FGSM](https://arxiv.org/abs/1908.06281)|NI-FGSM|ILSVRC 2012 验证集，1,000 类共 1,000 张图像。|
|[BSR](https://arxiv.org/abs/2308.10299)|BSR-CLIP|ImageNet 验证集，1,000 类共 1,000 张图像。|
|[CSR](https://proceedings.mlr.press/v306/nie26d.html)|CSR|通用分类用 ImageNet、CIFAR-10/100、STL-10、Caltech-101/256。细粒度用 Oxford Pets、Flowers102、Food101、Stanford Cars。场景用 SUN397、Country211。领域数据为 FGVC Aircraft、EuroSAT、DTD、PCAM。|
|[TTC](https://arxiv.org/abs/2503.03613)|TTC|通用分类用 ImageNet、CIFAR-10/100、STL-10、Caltech-101/256。细粒度用 Oxford Pets、Flowers102、Food101、Stanford Cars。场景用 SUN397、Country211。领域数据为 FGVC Aircraft、EuroSAT、DTD、PCAM。 TinyImageNet 用于微调对照。|

## 两个入口的约定

- 方法目录由 `lab/catalog.py` 维护。两个表单都从同一目录构建，后端用 `GenerationConfig` 校验方法名和公共参数。生成接口为 `lab/generation.py` 中的 `generate_block`，输入包含图像、配对顺序、配置、方法名和预算，按原顺序返回 RGB 图像。
- 单样本传入一个预算与评估模型，批量可以遍历预算和模型。两端都接受 steps、alpha、decay、clusters、seed、backbone。聚类数仅作用于 FOA-single。AnyAttack-mini 限用 B/32。作者实现与 IAU-FOA-2 使用各自代理配置。随机噪声、FGSM 与两个解码器忽略迭代步数。
- 新评测的本地随机方法从给定种子开始，后续按配对序号递增。旧批量记录可选择首对加一。作者入口保留各自的随机流程。并行浮点计算可能使多图批次与单张结果略有差异。
- 原图和目标图均分类正确才能计入定向命中率。单样本默认为两个候选类别加其他，批量用对应测试集十选一。同图可比较生成结果，比较命中率还需统一提示和判定条件。
