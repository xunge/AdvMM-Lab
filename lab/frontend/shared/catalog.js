"use strict";
function implementationTag(m) {
  if (!m.implementation) return "";
  const author = ["官方实现", "官方权重", "作者代码"].includes(
    m.implementation,
  );
  return (
    '<span class="implTag' +
    (author ? " author" : "") +
    '">' +
    esc(m.implementation) +
    "</span>"
  );
}
function methodInfo(m) {
  const source = m.url
    ? '<a href="' +
      esc(m.url) +
      '" target="_blank" rel="noopener">' +
      esc(m.paper) +
      " ↗</a>"
    : "无独立论文";
  return (
    "<strong>" +
    esc(m.name) +
    "</strong>　" +
    implementationTag(m) +
    "　" +
    source +
    "<p>" +
    esc(m.description) +
    "</p><p><b>本地实现</b>　" +
    esc(m.scope) +
    "</p><p><b>论文数据</b>　" +
    esc(m.datasets) +
    "</p>"
  );
}
function explain(container, name) {
  const m = env.methods.find((m) => m.name === name);
  if (m) container.querySelector(".methodNote").innerHTML = methodInfo(m);
}
function updateSelection(container) {
  const selected = container.querySelectorAll("input:checked").length;
  container.querySelector(".methodSelection").textContent =
    "已选择 " + selected + " 项　·　共 " + env.methods.length + " 项";
}
function syncChooser(id) {
  const container = $(id);
  for (const group of container.querySelectorAll("details")) {
    const num = group.querySelectorAll("input:checked").length;
    group.open = !!num;
    updateCount(group);
  }
  updateSelection(container);
  explain(
    container,
    container.querySelector("input:checked")?.value || env.methods[0].name,
  );
}
function updateCount(group) {
  const all = group.querySelectorAll("input").length;
  const number = group.querySelectorAll("input:checked").length;
  group.querySelector("small").textContent = number + " / " + all;
  group.classList.toggle("hasSelection", number > 0);
}
function renderChooser(id, defaults) {
  const container = $(id);
  const groups = [...new Set(env.methods.map((m) => m.group))];
  container.innerHTML =
    '<div class="methodSelection"></div><div class="methodNote"></div>' +
    groups
      .map(
        (group) =>
          "<details><summary>" +
          esc(group) +
          "<small></small></summary>" +
          env.methods
            .filter((m) => m.group === group)
            .map(
              (m) =>
                '<div class="methodLine"><label class="option"><input type="checkbox" value="' +
                esc(m.name) +
                '" ' +
                (m.missing.length
                  ? "disabled"
                  : defaults.includes(m.name)
                    ? "checked"
                    : "") +
                ">" +
                "<span>" +
                esc(m.name) +
                (m.missing.length ? " · 缺文件" : "") +
                "</span>" +
                implementationTag(m) +
                '</label><button type="button" class="link" aria-label="查看 ' +
                esc(m.name) +
                ' 详情" data-method="' +
                esc(m.name) +
                '">详情</button></div>',
            )
            .join("") +
          "</details>",
      )
      .join("");
  container.onclick = (e) => {
    const name = e.target.dataset.method;
    if (name) explain(container, name);
  };
  container.onchange = (e) => {
    const group = e.target.closest("details");
    if (!group) return;
    updateCount(group);
    updateSelection(container);
    explain(container, e.target.value);
  };
  syncChooser(id);
}
function initGuide() {
  const defenses = env.defense_papers.map((p) => ({
    ...p,
    name: p.paper,
    group: "防御处理",
    description:
      p.paper === "CSR"
        ? "比较原图与低通图的特征，差异过大时进行校正。"
        : "通过加噪后的特征稳定性选择校正方向。",
    scope: "仅在批量评测中作为图像预处理，使用 CLIP B/32，再交给所选模型判分。",
  }));
  const entries = [...env.methods, ...defenses];
  const impl = $("guideImplementation");
  impl.innerHTML =
    '<option value="">全部实现类型</option>' +
    [...new Set(env.methods.map((m) => m.implementation))]
      .map((label) => "<option>" + esc(label) + "</option>")
      .join("");
  const filter = $("guideFilter"),
    q = $("guideQuery");
  filter.innerHTML =
    '<option value="">全部分类</option>' +
    [...new Set(entries.map((m) => m.group))]
      .map((g) => "<option>" + esc(g) + "</option>")
      .join("");
  function draw() {
    const list = entries.filter(
      (m) =>
        (!filter.value || m.group === filter.value) &&
        (!impl.value || impl.value === m.implementation) &&
        [
          m.name,
          m.description,
          m.scope,
          m.datasets,
          m.paper,
          m.implementation,
          m.group,
        ]
          .join(" ")
          .toLowerCase()
          .includes(q.value.trim().toLowerCase()),
    );
    $("guideCount").textContent = list.length + " / " + entries.length + " 项";
    $("guideList").innerHTML =
      list
        .map(
          (m) =>
            "<article><div><small>" +
            esc(m.group) +
            "</small><h3>" +
            esc(m.name) +
            "</h3><small>" +
            (m.engine ? (m.once ? "单次生成" : "迭代生成") : "批量防御") +
            "</small></div><div>" +
            methodInfo(m) +
            "</div><div>" +
            (m.engine
              ? m.missing.length
                ? esc("缺少 " + m.missing.join("、"))
                : '<button data-one="' +
                  esc(m.name) +
                  '">单样本</button><button data-many="' +
                  esc(m.name) +
                  '">批量评测</button>'
              : '<button data-many="' + m.name + '">批量评测</button>') +
            "</div></article>",
        )
        .join("") || "<p>未找到匹配的方法。</p>";
  }
  q.oninput = filter.onchange = impl.onchange = draw;
  $("guideList").onclick = (e) => {
    const { one, many } = e.target.dataset;
    if (one) {
      $("preset").value = "";
      apply({ ...defaults, steps: 10, question: $("question").value }, [one]);
      show("work");
    } else if (many) {
      const defense = ["CSR", "TTC"].includes(many);
      pendingPlan = {
        dataset: "imagenette",
        count: 10,
        steps: 10,
        backbone: "B32",
        seed: 2023,
        seed_origin: 1,
        alpha: 1,
        methods: [defense ? "MI-FGSM" : many],
        judges: ["qwen25"],
        budgets: [16],
        defenses: defense ? [many.toLowerCase()] : [],
      };
      show("bench");
    }
  };
  draw();
  if (location.hash === "#guide" && page === "work") show("guide");
}
