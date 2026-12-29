function historyTable() {
  const jobs = list.filter(
    (x) =>
      (!$("filter").value || x.state === $("filter").value) &&
      [x.id, x.source, x.target, judgeName(x), ...x.methods]
        .join(" ")
        .toLowerCase()
        .includes($("search").value.trim().toLowerCase()),
  );
  $("joblist").innerHTML = jobs.length
    ? table(
        ["任务编号", "类别", "评估模型", "预算 / 步数", "方法", "状态", "操作"],
        jobs.map((r) => [
          '<button class="link" data-action="view" data-id="' +
            r.id +
            '">' +
            r.id +
            "</button>",
          esc(r.source + " → " + r.target),
          esc(judgeName(r)),
          esc(r.eps + " / " + (r.methods.every(once) ? "—" : r.steps)),
          esc(r.methods.join(" / ")),
          tag(
            state[r.state] +
              (r.progress
                ? " " + r.progress.current + "/" + r.progress.total
                : ""),
          ),
          action(r),
        ]),
      )
    : "没有匹配的记录";
}
$("filter").onchange = historyTable;
$("search").oninput = historyTable;
$("export").onclick = () => {
  const rows = Array.from($("chart").querySelectorAll("tr"), (r) =>
    Array.from(
      r.cells,
      (c) => '"' + c.textContent.replaceAll('"', '""') + '"',
    ).join(","),
  );
  saveFile("vl-comparison.csv", "\ufeff" + rows.join("\r\n"), "text/csv");
};
function compare() {
  const group = new Map();
  for (const r of list.filter((v) =>
    ["done", "archived", "failed"].includes(v.state),
  )) {
    for (const m of r.methods) {
      const key = [
        m,
        judgeName(r),
        (r.question === "english"
          ? "英文"
          : r.question === "object"
            ? "物体"
            : "动物") +
          "/" +
          (r.tokens ?? 12),
        usesClip(m) ? r.backbone || "B32" : "—",
        r.eps,
        once(m) ? "—" : r.steps,
        once(m) ? "—" : (r.alpha ?? 1),
        ["MI-FGSM", "NI-FGSM", "BSR-CLIP"].includes(m)
          ? "μ=" + (r.decay ?? 1)
          : m === "FOA-single"
            ? "K=" + (r.clusters ?? 6)
            : "—",
        r.device || "—",
      ].join("|");
      if (!group.has(key))
        group.set(key, {
          n: 0,
          hit: 0,
          all: 0,
          sum: 0,
          reviewed: 0,
          obvious: 0,
        });
      const g = group.get(key),
        x = r.rows?.find((v) => v.method === m);
      g.all++;
      if (["命中", "未命中"].includes(x?.status)) {
        g.n++;
        g.hit += +(x.status === "命中");
        g.sum += x.ssim;
        g.reviewed += +(!!x.visibility && x.visibility !== "待复核");
        g.obvious += +(x.visibility === "明显");
      }
    }
  }
  $("chart").innerHTML =
    '<h2>目标类别命中统计</h2><p>有效样本要求原图和目标图识别正确，输出图满足扰动预算并完成评估。失败与未运行项计入排除列。</p><div class="scroll">' +
    table(
      [
        "方法",
        "评估模型",
        "问题 / token",
        "CLIP",
        "预算 /255",
        "步数",
        "步长",
        "特有参数",
        "设备",
        "有效",
        "排除",
        "命中",
        "命中率",
        "平均 SSIM",
        "明显 / 已复核",
      ],
      Array.from(group, ([k, g]) => [
        ...k.split("|").map(esc),
        g.n,
        g.all - g.n,
        g.hit,
        g.n ? ((g.hit * 100) / g.n).toFixed(1) + "%" : "—",
        g.n ? (g.sum / g.n).toFixed(4) : "—",
        g.reviewed ? g.obvious + " / " + g.reviewed : "—",
      ]),
    ) +
    "</div><p>未进行论文 GPTScore 评分，不与论文成功率直接比较。</p><a href='/api/reviews.csv' download>下载人工复核记录 ↓</a>";
}
