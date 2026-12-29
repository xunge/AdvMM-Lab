function pct(n, d) {
  return d ? ((100 * n) / d).toFixed(1) + "%" : "—";
}
const average = (xs, k) =>
  xs.length ? xs.reduce((a, x) => a + x[k], 0) / xs.length : null;
const valid = (r) => ["命中", "未命中"].includes(r.status);
const countHits = (rs) => rs.filter((r) => r.status === "命中").length;
function groupRows(rows, keys) {
  const groups = new Map();
  for (const r of rows) {
    const id = keys.map((k) => r[k]).join("|");
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(r);
  }
  return [...groups.values()];
}
function gridSVG(columns, groups, caption) {
  const unit = Math.max(116, Math.floor(600 / columns.length)),
    width = 200 + columns.length * unit,
    h = 95 + 44 * groups.length;
  const text = (x, y, label, anchor = "middle", size = 13, fill = "#253044") =>
    '<text x="' +
    x +
    '" y="' +
    y +
    '" text-anchor="' +
    anchor +
    '" font-size="' +
    size +
    '" fill="' +
    fill +
    '">' +
    esc(label) +
    "</text>";
  let html =
    '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="' +
    esc(caption) +
    '" font-family="Arial, Microsoft YaHei, sans-serif" width="' +
    width +
    '" height="' +
    h +
    '" viewBox="0 0 ' +
    width +
    " " +
    h +
    '"><rect width="100%" height="100%" fill="#fff"/>' +
    text(10, 24, caption, "start", 15);
  columns.forEach((k, i) => (html += text(188 + unit * (i + 0.5), 55, k)));
  const max = Math.max(
    0.01,
    ...groups.flatMap((g) => g.values.map((c) => c.value || 0)),
  );
  groups.forEach(({ label, values }, i) => {
    const y = 66 + i * 44;
    html += text(10, y + 24, label, "start");
    values.forEach((cell, j) => {
      const x = 188 + unit * j,
        t = cell.value === null ? 0 : cell.value / max;
      const color =
        cell.value === null
          ? "#f2f3f5"
          : "rgb(" +
            [232 - 195 * t, 239 - 164 * t, 254 - 83 * t]
              .map(Math.round)
              .join(",") +
            ")";
      html +=
        '<rect x="' +
        x +
        '" y="' +
        y +
        '" width="' +
        (unit - 3) +
        '" height="41" fill="' +
        color +
        '"/>' +
        text(
          x + (unit - 3) / 2,
          y + 24,
          cell.label,
          "middle",
          13,
          t > 0.6 ? "white" : "#182642",
        );
    });
  });
  return (
    html +
    text(
      10,
      h - 5,
      "色阶按本图最大值归一化，灰色表示无有效数据",
      "start",
      11,
      "#596578",
    ) +
    "</svg>"
  );
}
function panel(title, content, note, svg = false) {
  return (
    '<section><div class="bar"><h2>' +
    esc(title) +
    "</h2>" +
    (svg ? '<button class="link" data-svg>导出 SVG ↓</button>' : "") +
    '</div><div class="scroll">' +
    content +
    "</div><p>" +
    esc(note) +
    "</p></section>"
  );
}
function stats(rows, cfg) {
  const raw = rows.filter((r) => r.defense === "raw");
  const budgets = [...cfg.budgets].sort((a, b) => a - b);
  const grid = cfg.methods.flatMap((m) =>
    budgets.map((e) => ({
      label: m + "  ·  " + e + "/255",
      values: cfg.judges.map((j) => {
        const rs = raw.filter(
            (r) => r.judge === j && r.method === m && r.eps === e && valid(r),
          ),
          n = rs.length,
          h = countHits(rs);
        return {
          value: n ? h / n : null,
          label: n ? pct(h, n) + "  (" + h + "/" + n + ")" : "—",
        };
      }),
    })),
  );
  let output = panel(
    "迁移命中率",
    gridSVG(
      cfg.judges.map((j) => modelLabels[j]),
      grid,
      "未处理 · 目标类别命中率",
    ),
    "括号中为命中数 / 有效数。每列使用该模型自身的基线，跨列的有效样本可能不同。",
    true,
  );
  if (cfg.judges.length > 1) {
    const index = new Map(
      raw.map((r) => [r.judge + "|" + r.sha256 + "|" + r.file, r]),
    );
    const matrix = cfg.judges.map((a) => ({
      label: modelLabels[a],
      values: cfg.judges.map((b) => {
        if (a === b) return { value: null, label: "—" };
        const paired = raw
          .filter((r) => r.judge === a && r.status === "命中")
          .map((r) => index.get(b + "|" + r.sha256 + "|" + r.file))
          .filter((r) => r && valid(r));
        const n = paired.length,
          h = countHits(paired);
        return {
          value: n ? h / n : null,
          label: n ? pct(h, n) + " (" + h + "/" + n + ")" : "—",
        };
      }),
    }));
    output += panel(
      "跨模型条件迁移",
      gridSVG(
        cfg.judges.map((j) => modelLabels[j]),
        matrix,
        "行模型已命中时，列模型也命中的比例",
      ),
      "按生成图摘要与文件名配对。仅统计两模型基线均正确且行模型已命中的记录，合并当前配置中的方法与预算。重复输入不代表独立样本。",
      true,
    );
  }
  const one = [...new Map(raw.map((r) => [r.file, r])).values()];
  const quality = cfg.methods.flatMap((m) =>
    ["lpips", "ssim", "psnr"].map((k) => ({
      label: m + " · " + k.toUpperCase(),
      values: budgets.map((e) => {
        const rs = one.filter(
          (r) => r.method === m && r.eps === e && Number.isFinite(r[k]),
        );
        return { n: rs.length, x: average(rs, k) };
      }),
    })),
  );
  output += panel(
    "预算与图像质量",
    qualitySVG(budgets, quality),
    "同一张图仅计一次。LPIPS 越低越相似，SSIM 与 PSNR 越高越相似。PSNR 单位为 dB，非有限值不参与均值。",
    true,
  );
  const byKey = new Map(raw.map((r) => [r.file + "|" + r.judge, r]));
  const paired = groupRows(
    rows.filter((r) => r.defense !== "raw"),
    ["judge", "method", "eps", "defense"],
  ).map((rs) => {
    const r = rs[0],
      before = (x) => byKey.get(x.file + "|" + x.judge);
    const common = rs.filter((x) => valid(x) && before(x) && valid(before(x)));
    const a = countHits(common.map(before)),
      b = countHits(common);
    const recovered = common.filter(
      (x) =>
        before(x).status === "命中" &&
        x.answer
          .trim()
          .toLowerCase()
          .replace(/[.!]+$/, "") === x.source,
    ).length;
    return [
      modelLabels[r.judge],
      r.method,
      r.eps,
      defenses[r.defense],
      common.length,
      pct(a, common.length),
      pct(b, common.length),
      common.length ? (((b - a) * 100) / common.length).toFixed(1) : "—",
      recovered + " / " + a,
    ];
  });
  if (paired.length) {
    const comparisons = paired.map(
      ([model, method, eps, defense, n, pre, post]) => ({
        label: model + " / " + eps,
        values: [pre, post].map((value) => ({
          label: value,
          value: n ? parseFloat(value) / 100 : null,
        })),
        method,
        defense,
      }),
    );
    for (const part of groupRows(comparisons, ["method", "defense"])) {
      const first = part[0];
      output += panel(
        first.method + " · " + first.defense,
        gridSVG(["处理前", "处理后"], part, "共同有效样本的目标命中率"),
        "左列为未处理结果，右列为防御处理后的结果。样本量见配对比较表。",
        true,
      );
    }
  }
  if (paired.length)
    output += panel(
      "防御前后配对比较",
      table(
        [
          "评估模型",
          "方法",
          "预算",
          "处理",
          "共同有效",
          "处理前",
          "处理后",
          "变化 / 百分点",
          "恢复原类",
        ],
        paired,
      ),
      "只统计处理前后都通过基线检查的图像。恢复原类的分母为其中处理前命中的数量。",
    );
  const details = groupRows(rows, ["judge", "method", "eps", "defense"]).map(
    (rs) => {
      const r = rs[0],
        n = rs.filter(valid).length,
        h = countHits(rs);
      return [
        modelLabels[r.judge],
        r.method,
        r.eps,
        defenses[r.defense],
        rs.length,
        n,
        rs.length - n,
        h,
        pct(h, n),
        pct(
          rs.filter(
            (x) =>
              x.original
                .toLowerCase()
                .trim()
                .replace(/[.!]+$/, "") === x.source,
          ).length,
          rs.length,
        ),
      ];
    },
  );
  return (
    output +
    panel(
      "完整分组统计",
      table(
        [
          "模型",
          "方法",
          "预算",
          "处理",
          "总计",
          "有效",
          "排除",
          "命中",
          "命中率",
          "原图准确率",
        ],
        details,
      ),
      "基线不符的样本保留在明细中。各预算共享相同输入，不应相加作为独立样本量。",
    )
  );
}
function qualitySVG(budgets, groups) {
  const h = 65 + groups.length * 46,
    w = 860,
    u = 655 / budgets.length;
  const label = (x, y, t) =>
    '<text x="' +
    x +
    '" y="' +
    y +
    '" fill="#223047" font-size="13">' +
    esc(t) +
    "</text>";
  let html =
    '<svg xmlns="http://www.w3.org/2000/svg" width="' +
    w +
    '" height="' +
    h +
    '" viewBox="0 0 ' +
    w +
    " " +
    h +
    '" font-family="Arial, Microsoft YaHei, sans-serif"><rect width="100%" height="100%" fill="white"/>' +
    label(10, 24, "指标均值 / 扰动预算");
  budgets.forEach((e, j) => (html += label(195 + j * u, 24, e + " / 255")));
  groups.forEach(({ label: name, values }, i) => {
    const y = 54 + i * 46,
      max = Math.max(0.00001, ...values.map((v) => v.x || 0));
    html += label(10, y, name);
    values.forEach(({ x, n }, j) => {
      const left = 195 + j * u;
      html += label(left, y, n ? x.toFixed(3) : "—");
      if (n)
        html +=
          '<path d="M' +
          left +
          " " +
          (y + 10) +
          "h" +
          (u - 22) +
          '" stroke="#e6ebf4" stroke-width="5"/><path d="M' +
          left +
          " " +
          (y + 10) +
          "h" +
          (Math.max(x, 0) / max) * (u - 22) +
          '" stroke="' +
          ["#3456bf", "#188477", "#ba672c"][i % 3] +
          '" stroke-width="5"/>';
    });
  });
  return html + label(10, h - 4, "条形长度按每行的最大均值归一化");
}
function draw() {
  const r = record,
    rows = r?.rows || [];
  $("inspect").hidden = !rows.length;
  $("paperActions").hidden = !rows.length;
  $("studyCSV").hidden = r?.state !== "done";
  $("figures").innerHTML = "";
  if (!r) {
    $("runMeta").textContent = "请先在批量评测中创建实验。";
    return;
  }
  $("studyCSV").href = "/api/studies/" + r.id + "/files/results.csv";
  const c = r.config;
  $("runMeta").textContent = [
    state[r.state],
    datasetName(c),
    c.count + " 对",
    c.backbone,
    "预算 " + c.budgets.join(" / "),
    c.steps + " 步（迭代方法）",
    "种子 " + c.seed,
    rows.length + " 条评估",
    r.error,
  ]
    .filter(Boolean)
    .join("　·　");
  if (rows.length) {
    $("figures").innerHTML = stats(rows, c);
    for (const [k, id] of Object.entries(filters)) {
      const value = $(id).value;
      const options = [...new Set(rows.map((r) => String(r[k])))];
      $(id).innerHTML =
        '<option value="">' +
        filterTitles[k] +
        "</option>" +
        options
          .map(
            (v) =>
              '<option value="' +
              esc(v) +
              '">' +
              esc(
                k === "defense"
                  ? defenses[v]
                  : k === "judge"
                    ? modelLabels[v]
                    : v,
              ) +
              "</option>",
          )
          .join("");
      if (options.includes(value)) $(id).value = value;
    }
    showSamples();
  }
}
const filters = {
  judge: "onlyModel",
  method: "onlyMethod",
  eps: "onlyBudget",
  defense: "onlyDefense",
};
const filterTitles = {
  judge: "全部模型",
  method: "全部方法",
  eps: "全部预算",
  defense: "全部处理",
};
for (const id of Object.values(filters))
  $(id).onchange = () => {
    rowPage = 0;
    showSamples();
  };
function showSamples() {
  const matches = record.rows.filter(
    (r) =>
      Object.entries(filters).every(
        ([key, id]) => !$(id).value || String(r[key]) === $(id).value,
      ) &&
      (!$("only").value || $("only").value === r.status),
  );
  const from = rowPage * 10;
  $("sampleTable").innerHTML = table(
    [
      "编号",
      "原图",
      "目标",
      "输出",
      "方法",
      "预算",
      "模型",
      "处理",
      "原图回答",
      "目标回答",
      "输出回答",
      "判定",
      "LPIPS",
      "SSIM",
    ],
    matches
      .slice(from, from + 10)
      .map((r) => [
        "#" + r.id,
        ...[
          thumb(r.src, record.config.dataset),
          thumb(r.tgt, record.config.dataset),
          "/api/studies/" + record.id + "/files/" + r.file,
        ].map(
          (url, i) =>
            '<img class="mini" src="' +
            url +
            '" alt="' +
            ["原图", "目标图", "生成图（处理前）"][i] +
            '">',
        ),
        r.method,
        r.eps,
        modelLabels[r.judge],
        defenses[r.defense],
        esc(r.original),
        esc(r.reference),
        esc(r.answer),
        tag(r.status, r.status === "基线不符"),
        r.lpips,
        r.ssim,
      ]),
  );
  $("rowNum").textContent =
    "共 " + matches.length + " 条 · 图片显示防御前的生成结果";
  $("backRows").disabled = rowPage === 0;
  $("moreRows").disabled = from + 10 >= matches.length;
}
$("only").onchange = () => {
  rowPage = 0;
  showSamples();
};
$("backRows").onclick = () => {
  rowPage--;
  showSamples();
};
$("moreRows").onclick = () => {
  rowPage++;
  showSamples();
};
$("sampleTable").onclick = (e) => {
  if (e.target.matches("img")) {
    $("large").src = e.target.src;
    $("caption").textContent = e.target.alt;
    $("zoom").showModal();
  }
};
$("figures").onclick = (e) => {
  if (e.target.hasAttribute("data-svg")) {
    const block = e.target.closest("section");
    saveFile(
      record.id + "-" + block.querySelector("h2").textContent + ".svg",
      new XMLSerializer().serializeToString(block.querySelector("svg")),
      "image/svg+xml",
    );
  }
};
$("saveReport").onclick = () => {
  const content = $("figures").cloneNode(true);
  content.querySelectorAll("button").forEach((b) => b.remove());
  saveFile(
    record.id + ".html",
    '<!doctype html><html lang="zh"><meta charset="utf-8"><title>迁移评测报告</title><style>body{margin:4%;font:14px/1.6 system-ui;color:#14213a}table{border-collapse:collapse;width:100%}th,td{padding:6px;text-align:left;border-bottom:1px solid #ddd}svg{width:100%;height:auto}section{break-inside:avoid}pre{white-space:pre-wrap}@page{size:A4 landscape}</style><h1>迁移与防御评测</h1><p>' +
      esc(record.id + " · " + $("runMeta").textContent) +
      "</p><p>测试图片双三次插值到 224×224。有效样本要求原图与目标图回答均正确。LPIPS 使用 SqueezeNet v0.1。</p>" +
      content.innerHTML +
      "<pre>" +
      esc(record.prompt + "\n" + JSON.stringify(record.config, null, 2)) +
      "</pre></html>",
    "text/html",
  );
};
