"use strict";
const papers = [
  [
    "攻击",
    "V-Attack",
    "CVPR 2026",
    "https://arxiv.org/abs/2511.20223",
    "https://github.com/Summu77/V-Attack",
    "V-Attack · 三编码器 / V-Align · 改编实现",
    "作者实现用原类别和目标类别文本引导值向量更新。V-Align 改用图像块双向匹配。",
  ],
  [
    "攻击",
    "IAU-FOA",
    "2026.10",
    "https://arxiv.org/abs/2610.06977",
    "https://github.com/jiaxiaojunQAQ/IAU-FOA",
    "IAU-FOA · 五代理 / IAU-FOA-2 · 双代理",
    "运行作者的增强与最优传输代码。保留 5 档亮度、白平衡扰动和 10 个聚类中心，双代理版仅使用 B/16 与 B/32。",
  ],
  [
    "攻击",
    "MPCAttack",
    "2026.03",
    "https://arxiv.org/abs/2603.04846",
    "https://github.com/LiYuanBoJNU/MPCAttack",
    "MPCAttack · 五代理 / MPC-CLIP · 损失消融",
    "原版融合图像与描述文本。消融版只用单 CLIP 图像分支，复用正负对比目标与动量规则。省略文本、InternVL 与 DINOv2，不能代表完整 MPCAttack。",
  ],
  [
    "防御",
    "CSR",
    "ICML 2026",
    "https://github.com/Summu77/CSR",
    "https://github.com/Summu77/CSR/tree/a5009cc02f1c7ec8a554a12e77cd1f171a0d60ce",
    "作者代码 · CLIP B/32",
    "用低通图像作参考。余弦相似度低于 0.85 时执行 3 步净化，最大校正量 4/255。",
  ],
  [
    "防御",
    "TTC",
    "CVPR 2025",
    "https://arxiv.org/abs/2503.03613",
    "https://github.com/Summu77/CSR/blob/a5009cc02f1c7ec8a554a12e77cd1f171a0d60ce/csr/defense/ttc.py",
    "CSR 仓库适配版 · CLIP B/32",
    "根据加噪前后特征稳定性加权合并扰动。采用仓库默认 3 步、阈值 0.3。两种防御都将处理图交给所选模型。",
  ],
];
$("bibliography").innerHTML = papers
  .map(
    ([type, name, date, url, code, scope, desc]) =>
      `<article><div><small>${type}　/　${date}</small><h3>${name}</h3></div><div><strong>${scope}</strong><p>${desc}</p></div><div><a href="${url}" target="_blank" rel="noopener">${name === "CSR" ? "项目" : "论文"} ↗</a>　<a href="${code}" target="_blank" rel="noopener">代码 ↗</a></div></article>`,
  )
  .join("");
$("paperPlan").onclick = () => {
  pendingPlan = {
    dataset: "imagenette",
    count: 10,
    methods: ["IAU-FOA-2", "MPC-CLIP", "MI-FGSM", "AnyAttack"],
    judges: ["qwen3_2b", "qwen25"],
    budgets: [16],
    defenses: ["jpeg", "csr", "ttc"],
    backbone: "B32",
    steps: 20,
    seed: 2023,
    alpha: 1,
    seed_origin: 0,
  };
  show("bench");
};
let paperData;
async function paperLoad() {
  const id = $("paperStudy").value;
  paperData = null;
  $("paperDetail").disabled = true;
  $("paperJudge").innerHTML = "";
  $("paperStats").textContent = id
    ? "正在读取实测结果…"
    : "暂无已完成的论文实验。可载入方案后提交。";
  if (!id) return;
  const d = await api("studies/" + id);
  if (d.config.defenses.some((k) => ["csr", "ttc"].includes(k)))
    d.files = (await api("studies/" + id + "/files/defenses.json")).files;
  if ($("paperStudy").value !== id) return;
  paperData = d;
  $("paperJudge").innerHTML = d.config.judges
    .map((j) => '<option value="' + j + '">' + modelLabels[j] + "</option>")
    .join("");
  $("paperDetail").disabled = false;
  paperDraw();
}
async function papersRefresh() {
  const [list, sets] = await Promise.all([api("studies"), api("datasets")]);
  $("paperStudy").innerHTML = list
    .filter(
      (r) =>
        r.state === "done" &&
        [...r.config.methods, ...r.config.defenses].some((x) =>
          [
            "IAU-FOA",
            "MPCAttack",
            "V-Attack",
            "V-Align",
            "IAU-FOA-2",
            "MPC-CLIP",
            "csr",
            "ttc",
          ].includes(x),
        ),
    )
    .map(
      (r) =>
        '<option value="' +
        r.id +
        '">' +
        esc(sets[r.config.dataset]?.name) +
        " · " +
        r.config.count +
        " 对 · " +
        r.id +
        "</option>",
    )
    .join("");
  await paperLoad();
}
function paperDraw() {
  const d = paperData;
  if (!d) return;
  const rows = d.rows.filter((r) => r.judge === $("paperJudge").value);
  const raw = rows.filter((r) => r.defense === "raw");
  const before = new Map(raw.map((r) => [r.file, r]));
  const groups = groupRows(rows, ["method", "eps", "defense"]);
  const hit = (r) => r.status === "命中";
  const ok = (r) => r.status !== "基线不符";
  const lines = groups.map((rs) => {
    const first = rs[0],
      common = rs.filter((r) => ok(r) && ok(before.get(r.file)));
    const n = common.length,
      a = common.filter((r) => hit(before.get(r.file))).length,
      b = common.filter(hit).length;
    return [
      first.method,
      first.eps,
      defenses[first.defense],
      ["csr", "ttc"].includes(first.defense)
        ? rs.filter((r) => d.files[r.defense + "-" + r.file].changed).length +
          "/" +
          rs.length
        : "—",
      rs.filter(ok).length + "/" + rs.length,
      n,
      n ? a + " → " + b : "—",
      n ? pct(b, n) : "—",
      n ? (b - a > 0 ? "+" : "") + (b - a) : "—",
    ];
  });
  $("paperStats").innerHTML =
    "<p>迭代 " +
    d.config.steps +
    " 步 · α = " +
    d.config.alpha +
    "/255 · 种子 " +
    d.config.seed +
    '　<a href="/api/studies/' +
    d.id +
    '/files/results.csv">下载明细 CSV</a></p><div class="paperTable">' +
    table(
      [
        "生成方法",
        "ε × 255",
        "处理",
        "像素改变",
        "基线有效",
        "共同有效",
        "命中 前 → 后",
        "处理后命中率",
        "净增",
      ],
      lines,
    ) +
    '</div><p>“像素改变”统计 CSR、TTC 处理后实际发生变化的生成图。命中数仅比较处理前后原图和目标图均答对的配对。未处理行提供参照，净增为负代表定向命中减少。</p><div id="paperExample"></div>';
  const choices = rows
    .filter((r) => ["csr", "ttc"].includes(r.defense))
    .sort(
      (a, b) =>
        Number(hit(before.get(b.file))) - Number(hit(before.get(a.file))) ||
        Number(d.files[b.defense + "-" + b.file].changed) -
          Number(d.files[a.defense + "-" + a.file].changed),
    );
  if (!choices.length) return;
  $("paperExample").innerHTML =
    '<div class="bar"><h2>逐样本核对</h2><select aria-label="核对样本" id="paperPair">' +
    choices
      .map(
        (r, i) =>
          '<option value="' +
          i +
          '">#' +
          r.id +
          " · " +
          r.method +
          " · " +
          r.eps +
          "/255 · " +
          r.defense.toUpperCase() +
          " · " +
          before.get(r.file).status +
          " → " +
          r.status +
          "</option>",
      )
      .join("") +
    '</select></div><div id="paperPics"></div>';
  function pics() {
    const r = choices[+$("paperPair").value],
      base = "/api/studies/" + d.id + "/files/";
    $("paperPics").innerHTML = [
      [thumb(r.src, d.config.dataset), "原图", r.source],
      [thumb(r.tgt, d.config.dataset), "目标图", r.target],
      [base + r.file, "生成图", before.get(r.file).answer],
      [
        base + r.defense + "-" + r.file,
        r.defense.toUpperCase() + " 处理后",
        r.answer,
      ],
    ]
      .map(
        ([url, title, answer]) =>
          '<figure><a href="' +
          url +
          '" target="_blank" rel="noopener"><img alt="' +
          title +
          '" src="' +
          url +
          '"></a><figcaption>' +
          title +
          " · " +
          esc(answer) +
          "</figcaption></figure>",
      )
      .join("");
  }
  $("paperPair").onchange = pics;
  pics();
}
$("paperStudy").onchange = () => paperLoad().catch((e) => notice(e.message));
$("paperJudge").onchange = paperDraw;
$("paperDetail").onclick = () => {
  studyId = paperData.id;
  show("analysis");
};
$("reloadPapers").onclick = () =>
  papersRefresh().catch((e) => notice(e.message));
window.addEventListener("pagechange", () => {
  if (page === "papers") $("reloadPapers").click();
});
if (location.hash === "#papers") show("papers");
