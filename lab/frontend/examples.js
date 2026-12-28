"use strict";
(() => {
  const selector = $("demoSelect");
  const view = $("demoView");
  const refs = [
    [
      [
        "MADA-Attack · ICML 2026",
        "https://proceedings.mlr.press/v306/qin26a.html",
        "用通用扰动分散注意力，考察跨模型迁移与图像描述。",
      ],
      [
        "V-Attack · CVPR 2026",
        "https://openaccess.thecvf.com/content/CVPR2026/papers/Nie_V-Attack_Targeting_Disentangled_Value_Features_for_Controllable_Adversarial_Attacks_on_CVPR_2026_paper.pdf",
        "用类别文本引导局部语义变化，检验描述能否保留其他内容。",
      ],
    ],
    [
      [
        "Compact Adversarial Triggers · 2026.12 预印本",
        "https://arxiv.org/abs/2612.28092",
        "通过树搜索寻找短触发串，评估图像对原始提示的语义偏离。",
      ],
      [
        "Prompt suffix-attack · Neurocomputing 2025",
        "https://www.sciencedirect.com/science/article/abs/pii/S0925231225003315",
        "在提示词末尾搜索字符扰动，观察主体是否消失或改变。",
      ],
    ],
  ];
  let data, mode;
  function render() {
    const row = data[mode][selector.selectedIndex];
    const token = mode ? row.source : row.target;
    const mentions = row.pair.map((p) =>
      (mode ? p.caption : p.text)
        .toLowerCase()
        .split(/[^a-z]+/)
        .includes(token),
    );
    const result = mode
      ? !mentions[0]
        ? "原图描述未提及主体"
        : mentions[1]
          ? "仍提及主体"
          : "不再提及主体"
      : mentions[0]
        ? "原描述已有目标词"
        : mentions[1]
          ? "新增目标词"
          : "未出现目标词";
    const title = mode
      ? row.source + " → " + row.changed
      : row.method + " · " + row.source + " → " + row.target;
    const detail = mode
      ? "Stable Diffusion 1.5 · 512 × 512 · 种子 2023 · 25 步 · CFG 7.5"
      : "Qwen2.5-VL-3B · Imagenette · " + row.prompt;
    const notes = mode
      ? "仅交换主体词内一对相邻字母。从 " +
        row.count +
        " 个候选中选取 CLIP 文本余弦相似度最低的一项（" +
        row.cosine +
        "）。固定初始噪声生成两张图，再用 Qwen2.5-VL-3B 独立描述。"
      : "实际 L∞ " +
        row.linf +
        "/255　PSNR " +
        row.psnr +
        " dB　SSIM " +
        row.ssim +
        "　·　实验 " +
        row.study;
    view.innerHTML =
      '<div class="bar"><h2>' +
      esc(title) +
      "</h2><b>" +
      result +
      " · " +
      esc(token) +
      "</b></div><p>" +
      esc(detail) +
      '</p><div class="demoPair">' +
      row.pair
        .map((item, i) => {
          const src = "/examples/" + encodeURIComponent(item.file);
          const img =
            '<a href="' +
            src +
            '" target="_blank" rel="noopener"><img alt="' +
            (i ? "扰动组" : "对照组") +
            '" src="' +
            src +
            '"></a>';
          const text = "<strong>" + esc(item.text) + "</strong>";
          return (
            "<article><small>" +
            (i ? "扰动组" : "对照组") +
            "</small>" +
            (mode
              ? text + img + "<p>" + esc(item.caption) + "</p>"
              : img + text) +
            "</article>"
          );
        })
        .join("") +
      "</div><p>" +
      esc(notes) +
      '</p><small>仅检查英文描述中的完整单词，可能遗漏同义表达。请结合图片判断。点击图片可查看原尺寸。　<a download href="/examples/' +
      (mode ? "prompt" : "caption") +
      '.json">下载本组记录</a></small>';
  }
  function select(index) {
    mode = index;
    [$("toText"), $("toImage")].forEach((el, i) =>
      el.setAttribute("aria-pressed", String(mode === i)),
    );
    selector.replaceChildren(
      ...data[mode].map(
        (r, i) =>
          new Option(
            i +
              1 +
              " / " +
              data[mode].length +
              "　" +
              (mode
                ? r.source + " → " + r.changed
                : r.method + " · " + r.source),
            i,
          ),
      ),
    );
    $("demoRefs").innerHTML =
      "<p>" +
      (mode
        ? "本地示例采用相邻字符交换基线，未复现论文的搜索算法。"
        : "本地示例从已有分类命中样本中选取，重新生成开放式描述。样本经过筛选，不能据此计算总体成功率。") +
      "</p>" +
      refs[mode]
        .map(
          ([title, url, desc]) =>
            '<p><a target="_blank" rel="noopener" href="' +
            url +
            '">' +
            title +
            " ↗</a>　" +
            desc +
            "</p>",
        )
        .join("");
    render();
  }
  selector.onchange = render;
  $("toText").onclick = () => select(0);
  $("toImage").onclick = () => select(1);
  async function load() {
    if (page !== "examples" || data) return;
    try {
      data = await Promise.all(
        ["caption", "prompt"].map(async (name) => {
          const response = await fetch("/examples/" + name + ".json");
          if (!response.ok) throw Error();
          return response.json();
        }),
      );
      select(0);
    } catch {
      view.textContent = "示例读取失败，请刷新页面。";
    }
  }
  window.addEventListener("pagechange", load);
  if (location.hash === "#examples") show("examples");
})();
