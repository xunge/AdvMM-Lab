"""Public descriptions, paper datasets and execution capabilities shared by both workflows."""

PAPERS = {
    "M-Attack": (
        "2503.10635",
        "主实验取 NIPS 2017 对抗竞赛集 100 张，附录扩至 1,000 张。描述任务用 ImageNet 原图和 COCO 2014 验证集目标图。",
    ),
    "FOA-Attack": (
        "https://papers.neurips.cc/paper_files/paper/2025/file/540a3bf4863672cdaebfed69fa2ce335-Paper-Conference.pdf",
        "NIPS 2017 原图 1,000 张，MS COCO 验证集目标图 1,000 张。",
    ),
    "AnyAttack": (
        "2410.05346",
        "LAION-400M 用于自监督预训练。下游使用 MS COCO、Flickr30K 和 SNLI-VE，覆盖检索、描述和视觉蕴涵，每项任务取 1,000 张。",
    ),
    "IAU-FOA": (
        "2610.06977",
        "NIPS 2017 原图 1,000 张，定向实验从 MS COCO 验证集抽取 1,000 张目标图。",
    ),
    "MPCAttack": (
        "2603.04846",
        "NIPS 2017 的 ImageNet 子集 1,000 张，Flickr30K 取 1,000 张及其描述，另用 MME 做是非问答。",
    ),
    "V-Attack": (
        "2511.20223",
        "MS COCO 2017 验证集 300 张与 ImageNet 1,000 张，问答只使用 COCO。",
    ),
    "FGSM": ("1412.6572", "MNIST、CIFAR-10 分类实验，另有 ImageNet 图像示例。"),
    "PGD": ("1706.06083", "MNIST、CIFAR-10，用于评估鲁棒训练与分类攻击。"),
    "MI-FGSM": ("1710.06081", "NIPS 2017 的 ImageNet 兼容数据集，1,000 张竞赛图像。"),
    "DI-FGSM": ("1803.06978", "ImageNet 验证集中各参与模型均正确分类的 5,000 张图像。"),
    "TI-FGSM": ("1904.02884", "NIPS 2017 的 ImageNet 兼容数据集，1,000 张图像。"),
    "NI-FGSM": ("1908.06281", "ILSVRC 2012 验证集，1,000 类共 1,000 张图像。"),
    "BSR": ("2308.10299", "ImageNet 验证集，1,000 类共 1,000 张图像。"),
}
BENCHMARKS = "通用分类用 ImageNet、CIFAR-10/100、STL-10、Caltech-101/256。细粒度用 Oxford Pets、Flowers102、Food101、Stanford Cars。场景用 SUN397、Country211。领域数据为 FGVC Aircraft、EuroSAT、DTD、PCAM。"
PAPERS["CSR"] = ("https://proceedings.mlr.press/v306/nie26d.html", BENCHMARKS)
PAPERS["TTC"] = ("2503.03613", BENCHMARKS + " TinyImageNet 用于微调对照。")


def reference(paper):
    if not paper:
        return dict(paper=None, url=None, datasets="无对应论文数据集。使用当前实验的输入图像。")
    url, datasets = PAPERS[paper]
    return dict(
        paper=paper,
        url=url if url.startswith("https") else "https://arxiv.org/abs/" + url,
        datasets=datasets,
    )


CATALOG = {}


def add(
    name,
    group,
    engine,
    description,
    scope,
    paper=None,
    *,
    clip=False,
    once=False,
    implementation=None,
):
    if not implementation:
        implementation = {
            "official": "官方权重" if once else "官方实现",
            "baseline": "随机对照" if once and not clip else "本地适配",
            "iau": "缩减配置",
            "contrast": "消融实现",
            "mini": "自训权重",
            "iterate": "简化实现",
            "ensemble": "作者代码",
        }[engine]
    CATALOG[name] = dict(
        name=name,
        implementation=implementation,
        group=group,
        engine=engine,
        description=description,
        scope=scope,
        clip=clip,
        once=once,
        **reference(paper),
    )


add(
    "M-Attack",
    "多模态对抗攻击方法",
    "official",
    "对原图做随机裁剪，让不同视角的全局视觉特征接近目标图。",
    "作者代码，三编码器集成。",
    "M-Attack",
)
add(
    "FOA-Attack",
    "多模态对抗攻击方法",
    "official",
    "除整体语义外，把图像块聚成局部区域，再用最优传输匹配区域分布。",
    "作者代码，同时评价全局与局部匹配。",
    "FOA-Attack",
)
add(
    "AnyAttack",
    "多模态对抗攻击方法",
    "official",
    "从目标图提取特征，由预训练解码器一次生成可加到原图的噪声。",
    "使用作者 coco_bi.pt 权重，不重新预训练。",
    "AnyAttack",
    once=True,
)
add(
    "IAU-FOA",
    "多模态对抗攻击方法",
    "iau",
    "用不同亮度、白平衡下的局部和全局匹配联合优化。",
    "作者五代理配置，使用三套 CLIP、InternVL3-1B 和 DINOv2。",
    "IAU-FOA",
    implementation="作者代码",
)
add(
    "IAU-FOA-2",
    "多模态对抗攻击方法",
    "iau",
    "在不同亮度和白平衡下对齐全局与局部特征，允许局部区域不完全匹配。",
    "使用作者入口，原文五代理缩至 CLIP B/16 与 B/32。",
    "IAU-FOA",
)
add(
    "MPCAttack",
    "多模态对抗攻击方法",
    "ensemble",
    "联合原图、目标图和自动生成的描述，在多个视觉特征空间中对比优化。",
    "三套 CLIP 与 InternVL3、DINOv2 联合生成，保留文本分支。",
    "MPCAttack",
    implementation="作者代码",
)
add(
    "MPC-CLIP",
    "多模态对抗攻击方法",
    "contrast",
    "比较当前图与原图、目标图的相似度，同时拉近目标、远离来源。",
    "仅保留图像对比损失和动量更新，省略文本及其他代理。",
    "MPCAttack",
    clip=True,
)
add(
    "V-Attack",
    "多模态对抗攻击方法",
    "ensemble",
    "利用值向量自增强与类别文本定位相关区域，让特征向目标语义靠近。",
    "作者三编码器集成。使用原类别与目标类别文本，目标图仅用于基线判分。",
    "V-Attack",
    implementation="作者代码",
)
add(
    "V-Align",
    "多模态对抗攻击方法",
    "baseline",
    "从注意力层提取值向量，寻找双向最近邻图像块并结合全局相似度。",
    "参考 V-Attack 的局部特征消融，未用文本引导及自值增强。",
    "V-Attack",
    implementation="改编实现",
    clip=True,
)
for name, desc in [
    ("FGSM", "只计算一次梯度，按梯度符号和预算更新像素。"),
    ("PGD", "在预算范围内随机初始化，每次更新后都将像素投影回允许范围。"),
    ("MI-FGSM", "累积归一化梯度的动量，减少各轮更新方向的波动。"),
    ("DI-FGSM", "随机缩放和补边，再计算不同输入视图下的梯度。"),
    ("TI-FGSM", "用高斯卷积平滑梯度，减轻位置变化对更新方向的影响。"),
    ("NI-FGSM", "先沿已有动量前瞻一步，再计算当前位置的更新方向。"),
    ("BSR-CLIP", "把图像分块打乱、旋转并汇总多视图梯度，保存时保留原图布局。"),
]:
    add(
        name,
        "传统梯度攻击方法",
        "baseline",
        desc,
        "采用单个 CLIP 的图像余弦距离，原论文采用分类任务。",
        "BSR" if name == "BSR-CLIP" else name,
        clip=True,
        once=name == "FGSM",
    )
add(
    "M-single",
    "消融实验方法",
    "iterate",
    "随机裁剪原图，只匹配一个编码器的全局特征。",
    "本地消融，数据集栏对应参考论文。",
    "M-Attack",
    clip=True,
)
add(
    "FOA-single",
    "消融实验方法",
    "iterate",
    "在全局匹配上增加图像块聚类，比较区域间的传输代价。",
    "单编码器近似版，可调整聚类数。",
    "FOA-Attack",
    clip=True,
)
add(
    "AnyAttack-mini",
    "消融实验方法",
    "mini",
    "用小型解码器将目标特征转换为像素扰动。",
    "本地模型用合成纹理训练，仅适配 B/32。数据集栏对应参考论文。",
    "AnyAttack",
    once=True,
)

add(
    "Gaussian",
    "随机扰动对照",
    "baseline",
    "向原图加入截断高斯噪声，观察随机变化对分类的影响。",
    "标准差为预算的一半。生成时不用目标图，判分沿用同一目标。",
    once=True,
)
