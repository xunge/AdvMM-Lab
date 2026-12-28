const $ = (id) => document.getElementById(id);
const esc = (v) =>
  String(v ?? "—").replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const state = {
  queued: "排队中",
  running: "运行中",
  stopping: "取消中",
  cancelled: "已取消",
  interrupted: "已中断",
  done: "已结束",
  failed: "失败",
  archived: "历史记录",
};
const names = {
  papers: ["论文复现", "对照论文实现、实验配置与本地模型的实际回答。"],
  bench: ["批量评测", "在同一组图像上比较生成方法、模型和防御处理。"],
  corpus: [
    "样本库",
    "各测试集统一缩放至 224 × 224，每类各有 10 张原图和 10 张目标图。",
  ],
  analysis: ["迁移与防御", "按模型和扰动预算检查命中率、感知距离与防御效果。"],
  work: ["单样本实验", "配置图像对与生成方法，比较扰动前后的模型回答。"],
  jobs: ["任务中心", "单卡串行执行。重试保留原始记录，创建独立任务。"],
  compare: [
    "算法对比",
    "统计本地类别回答，按实验预算与步数分组。同一图片重复运行会分别计数。",
  ],
  models: [
    "模型与环境",
    "仅使用本地权重。文件存在性检查与实际运行状态分开记录。",
  ],
};
const img = [
  { label: "猫", url: "/samples/cat.png" },
  { label: "狗", url: "/samples/dog.png" },
];
let list = [],
  selected = "",
  method = "",
  env,
  page = "work",
  last = "",
  loading = false;
function notice(s = "") {
  $("notice").hidden = !s;
  $("notice").textContent = s;
}
async function api(url, body) {
  const response = await fetch(
    "/api/" + url,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const data = await response.json();
  if (!response.ok)
    throw Error(
      typeof data.detail === "string" ? data.detail : "请检查图片、类别或参数",
    );
  return data;
}
function show(p) {
  page = p;
  document.querySelectorAll(".page").forEach((el) => (el.hidden = el.id !== p));
  document
    .querySelectorAll("nav button")
    .forEach((el) => el.classList.toggle("on", el.dataset.page === p));
  $("title").textContent = names[p][0];
  $("subtitle").textContent = names[p][1];
  $("pick").hidden = p !== "work";
  notice();
  window.dispatchEvent(new Event("pagechange"));
}
document.querySelectorAll("nav button").forEach(
  (el) =>
    (el.onclick = () => {
      show(el.dataset.page);
      refresh();
    }),
);
function inputs() {
  $("inputs").innerHTML = img
    .map(
      (v, i) =>
        '<div><label class="upload"><img alt="' +
        (i ? "目标" : "原图") +
        '" src="' +
        v.url +
        '"><input hidden type=file accept="image/png,image/jpeg"><span>' +
        (i ? "目标图" : "原图") +
        ' ＋</span></label><input aria-label="' +
        (i ? "目标类别" : "原类别") +
        '" type=text pattern="[一-龥a-zA-Z]{1,12}" required value="' +
        esc(v.label) +
        '"></div>',
    )
    .join("");
  document
    .querySelectorAll("#inputs input[type=text]")
    .forEach((el, i) => (el.oninput = () => (img[i].label = el.value)));
  document.querySelectorAll("#inputs input[type=file]").forEach(
    (el, i) =>
      (el.onchange = () => {
        const f = el.files[0];
        if (!f) return;
        if (f.size > 8000000 || !["image/png", "image/jpeg"].includes(f.type))
          return notice("请选择小于 8 MB 的 PNG 或 JPG");
        const reader = new FileReader();
        reader.onload = () => {
          img[i] = { url: reader.result, label: "" };
          inputs();
          notice("请填写新图片的类别。");
        };
        reader.readAsDataURL(f);
      }),
  );
}
$("swap").onclick = () => {
  img.reverse();
  inputs();
};
function options() {
  const option = (m) =>
    '<label class="option" title="' +
    esc(m.missing.join("、")) +
    '"><input type=checkbox value="' +
    esc(m.name) +
    '" ' +
    (m.missing.length ? "disabled" : m.revision ? "checked" : "") +
    ">" +
    esc(m.name) +
    (m.missing.length ? " · 缺文件" : "") +
    "</label>";
  const current = $("judge_id").value;
  $("judge_id").innerHTML = env.judges
    .map(
      (j) =>
        '<option value="' +
        esc(j.id) +
        '" ' +
        (j.ready ? "" : "disabled") +
        ">" +
        esc(j.name) +
        (j.ready ? "" : " · 未就绪") +
        "</option>",
    )
    .join("");
  if (env.judges.some((j) => j.ready && j.id === current))
    $("judge_id").value = current;
  $("transfer").innerHTML = env.methods
    .filter((m) => transfer.includes(m.name))
    .map(option)
    .join("");
  $("judgeList").innerHTML = env.judges
    .map(
      (j) =>
        '<label class="option"><input type="checkbox" value="' +
        esc(j.id) +
        '" ' +
        (!j.ready ? "disabled" : j.id === "qwen3" ? "" : "checked") +
        ">" +
        esc(j.name) +
        "</label>",
    )
    .join("");
  $("baselines").innerHTML = env.methods
    .filter((m) => baselineNames.includes(m.name))
    .map(option)
    .join("");
  $("methods").innerHTML = env.methods
    .filter((m) => m.revision)
    .map(option)
    .join("");
  $("lite").innerHTML = env.methods
    .filter(
      (m) =>
        !m.revision &&
        !baselineNames.includes(m.name) &&
        !transfer.includes(m.name),
    )
    .map(option)
    .join("");
  plan();
}
const transfer = ["DI-FGSM", "TI-FGSM", "NI-FGSM", "BSR-CLIP", "V-Align"];
const hints = {
  qwen25: "3B · 中文分类",
  qwen3: "32B · 显存不足时部分加载至 CPU",
  qwen3_2b: "2B · 轻量 Qwen3",
  smol: "500M · 推荐英文分类和英文标签",
  intern: "1B · InternVL3",
};
const baselineNames = ["FGSM", "PGD", "MI-FGSM", "Gaussian"];
const sweeps = {
  eps: [4, 8, 16],
  steps: [10, 50, 100],
  judge_id: [],
  backbone: ["B32", "B16"],
};
const defaults = {
  eps: 16,
  steps: 300,
  alpha: 1,
  seed: 2023,
  decay: 1,
  clusters: 6,
  backbone: "B32",
  tokens: 12,
  question: "animal",
};
const once = (m) => m.startsWith("Any") || ["FGSM", "Gaussian"].includes(m);
const usesClip = (m) =>
  [...transfer, "FGSM", "PGD", "MI-FGSM", "M-single", "FOA-single"].includes(m);
const judgeName = (r) =>
  env.judges.find((j) => j.id === (r.judge_id || "qwen25"))?.name ||
  r.qwen_path;
const selectedMethods = () =>
  Array.from(
    document.querySelectorAll("#form input:checked:not(#judgeList input)"),
    (i) => i.value,
  );
function apply(config, methods) {
  for (const [key, value] of Object.entries(defaults))
    $(key).value = config[key] ?? value;
  for (const el of document.querySelectorAll(
    "#form input[type=checkbox]:not(#judgeList input)",
  ))
    el.checked = !el.disabled && methods.includes(el.value);
  $("transferBox").open = !!$("transfer").querySelector(":checked");
  $("baselines").parentElement.open =
    !!$("baselines").querySelector(":checked");
  $("ablation").open = !!$("lite").querySelector(":checked");
  $("sweep").value = "";
  plan();
}
function plan() {
  $("judgeList").hidden = $("sweep").value !== "judge_id";
  sweeps.judge_id = Array.from(
    document.querySelectorAll("#judgeList input:checked"),
    (i) => i.value,
  );
  const k = $("sweep").value,
    n = sweeps[k]?.length ?? 1,
    m = selectedMethods();
  $("modelHint").textContent = hints[$("judge_id").value] || "";
  $("plan").textContent =
    n +
    " 个任务 · 共生成 " +
    n * m.length +
    " 张图" +
    (m.some(once) ? "。单次生成方法忽略迭代参数。" : "");
  for (const id of ["steps", "eps", "judge_id", "backbone"])
    $(id).disabled = id === k;
}
$("form").onchange = (e) => {
  if (e.target.id === "question") {
    const en = { 猫: "cat", 狗: "dog", 熊猫: "panda" };
    const map =
      e.target.value === "english"
        ? en
        : Object.fromEntries(Object.entries(en).map(([a, b]) => [b, a]));
    for (const x of img)
      if (Object.hasOwn(map, x.label)) x.label = map[x.label];
    inputs();
  }
  if (
    e.target.matches("input[type=checkbox]:not(#judgeList input),#eps,#steps")
  )
    $("preset").value = "";
  plan();
};
$("preset").onchange = () => {
  const key = $("preset").value;
  if (!key) return;
  const methods = {
    quick: ["FGSM", "PGD"],
    paper: env.methods.filter((m) => m.revision).map((m) => m.name),
    controls: baselineNames,
    transfer,
    local: ["M-single", "FOA-single"],
  };
  apply(
    {
      question: $("question").value,
      steps: { quick: 10, paper: 300, controls: 40, transfer: 40, local: 50 }[
        key
      ],
    },
    methods[key],
  );
};
$("reset").onclick = () => {
  $("preset").value = "paper";
  $("preset").onchange();
};
$("reuse").onclick = () => {
  const r = list.find((x) => x.id === selected);
  if (!r) return;
  img.splice(
    0,
    2,
    ...["source", "target"].map((k) => ({
      url: link(r, k + ".png"),
      label: r[k],
    })),
  );
  inputs();
  apply(r, r.methods);
  $("judge_id").value = r.judge_id || "qwen25";
  $("preset").value = "";
  plan();
  notice("已复制图像和配置，可修改后提交新实验。");
};
$("form").onsubmit = async (e) => {
  e.preventDefault();
  const methods = selectedMethods();
  if (!methods.length) return notice("请至少选择一种已就绪的方法。");
  const sweep = $("sweep").value;
  if (sweep === "steps" && methods.every(once))
    return notice("步数扫描需要迭代方法");
  if (sweep === "backbone" && !methods.some(usesClip))
    return notice("请选择支持切换编码器的算法");
  if (sweep === "judge_id" && sweeps.judge_id.length < 2)
    return notice("请至少选择两种已就绪的模型");
  if (
    methods.includes("AnyAttack-mini") &&
    (sweep === "backbone" || $("backbone").value === "B16")
  )
    return notice("mini 仅支持 B32");
  if (
    $("question").value === "english" &&
    img.some((x) => !/^[a-z]+$/i.test(x.label))
  )
    return notice("英文分类请使用英文标签，例如 cat 和 dog");
  const ids = [];
  $("start").disabled = true;
  try {
    const payload = {
      methods,
      judge_id: $("judge_id").value,
      ...Object.fromEntries(
        Object.entries(defaults).map(([k, v]) => [
          k,
          typeof v === "number" ? +$(k).value : $(k).value,
        ]),
      ),
      source: img[0].label,
      target: img[1].label,
    };
    for (const [i, key] of ["src", "tgt"].entries()) {
      if (img[i].url.startsWith("data:"))
        payload[key] = img[i].url.split(",")[1];
      else {
        const data = await (await fetch(img[i].url)).arrayBuffer();
        payload[key] = btoa(
          Array.from(new Uint8Array(data), (b) => String.fromCharCode(b)).join(
            "",
          ),
        );
      }
    }
    for (const v of sweeps[sweep] || [null]) {
      ids.push(
        (await api("jobs", sweep ? { ...payload, [sweep]: v } : payload)).id,
      );
    }
    selected = ids[0];
    method = "";
    notice("已加入 " + ids.length + " 个任务，可在任务中心查看。");
    await refresh();
  } catch (err) {
    notice(
      (ids.length ? "已提交 " + ids.length + " 个任务，后续提交失败。" : "") +
        err.message,
    );
  } finally {
    $("start").disabled = false;
  }
};
const tag = (v, w = false) =>
  '<span class="tag ' + (w ? "warn" : "") + '">' + esc(v) + "</span>";
function table(headers, rows) {
  return (
    "<table><thead><tr>" +
    headers.map((x) => "<th>" + x + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows
      .map(
        (r) => "<tr>" + r.map((v) => "<td>" + v + "</td>").join("") + "</tr>",
      )
      .join("") +
    "</tbody></table>"
  );
}
function action(r) {
  if (r.state === "stopping") return "取消中";
  const a = ["queued", "running"].includes(r.state) ? "cancel" : "retry";
  if (
    a === "retry" &&
    !r.methods?.every((m) =>
      env.methods.some((x) => x.name === m && !x.missing.length),
    )
  )
    return "";
  return (
    '<button data-action="' +
    a +
    '" data-id="' +
    r.id +
    '">' +
    (a === "cancel" ? "取消任务" : "重新运行") +
    "</button>"
  );
}
function link(r, f) {
  return "/api/jobs/" + r.id + "/files/" + f;
}
async function tracePlot(r, item) {
  const id = item.method;
  const detail = await api("jobs/" + r.id);
  if (
    selected !== r.id ||
    (method &&
      r.rows.some((x) => x.method === method && x.sha256) &&
      method !== id)
  )
    return;
  const trace = detail.rows.find((x) => x.method === id)?.trace || [];
  const ys = trace.map((o) =>
    typeof o === "number" ? o : o.img0_local_similarity,
  );
  if (!ys.length || !ys.every(Number.isFinite)) return;
  const lo = Math.min(...ys),
    hi = Math.max(...ys);
  const points = ys
    .map(
      (v, i) =>
        (i * 720) / Math.max(1, ys.length - 1) +
        "," +
        (90 - (80 * (v - lo)) / Math.max(hi - lo, 0.00001)),
    )
    .join(" ");
  $("plot").innerHTML =
    '<div class="bar"><b>' +
    esc(id) +
    (typeof trace[0] === "number" ? " · 损失" : " · 局部相似度") +
    "</b><small>" +
    ys.length +
    " 步　" +
    lo.toFixed(3) +
    " – " +
    hi.toFixed(3) +
    '</small></div><svg viewBox="0 0 720 100" width="100%" role="img" aria-label="逐步局部相似度"><path d="M0 10H720M0 50H720M0 90H720" stroke="#dfe8ec"/><polyline fill="none" stroke="#3156cc" stroke-width="1.8" points="' +
    points +
    '"/></svg><small>各方法损失定义不同，曲线仅用于检查本次迭代。</small>';
}
function render() {
  const r = list.find((x) => x.id === selected) || list[0];
  if (!r) {
    $("state").innerHTML = tag("等待首次实验");
    $("runconfig").textContent = "提交后在此查看实时进度、回答和差分图。";
    return;
  }
  selected = r.id;
  $("pick").value = r.id;
  const rows = r.rows || [],
    valid = rows.filter((x) => x.sha256),
    item = valid.find((x) => x.method === method) || valid[0];
  $("state").innerHTML = tag(
    r.state === "running"
      ? r.status || "启动中"
      : r.state === "done" && r.status?.includes("异常")
        ? "部分异常"
        : state[r.state],
    ["failed", "cancelled", "interrupted"].includes(r.state) ||
      r.status?.includes("异常"),
  );
  $("reuse").hidden =
    !["source.png", "target.png"].every((f) => r.artifacts.includes(f)) ||
    !r.methods.every((m) => env.methods.some((x) => x.name === m));
  $("runconfig").textContent = [
    judgeName(r),
    r.id,
    r.source + " → " + r.target,
    "预算 " + r.eps + "/255",
    r.methods.some((x) => !once(x)) ? r.steps + " 步" : "单次生成",
    r.device?.toUpperCase(),
  ]
    .filter(Boolean)
    .join("　·　");
  $("progress").innerHTML = r.progress
    ? "<small>" +
      esc(r.progress.method) +
      " · " +
      r.progress.current +
      " / " +
      r.progress.total +
      ' 步</small><div class="meter"><div style="width:' +
      (100 * r.progress.current) / r.progress.total +
      '%"></div></div>'
    : "";
  $("tabs").innerHTML = valid
    .map(
      (x) =>
        '<button class="' +
        (x === item ? "on" : "") +
        '">' +
        esc(x.method) +
        "</button>",
    )
    .join("");
  let pics = [
    ["source", "01　原图"],
    ["target", "02　目标图"],
  ];
  if (item)
    pics.push(
      [item.method + "-diff", "03　绝对差 ×12"],
      [item.method, "04　输出图"],
    );
  $("pictures").innerHTML = pics
    .filter(([n]) => r.artifacts.includes(n + ".png"))
    .map(
      ([n, l]) =>
        "<figure>" +
        l +
        '<img alt="' +
        l +
        '" src="' +
        link(r, n + ".png") +
        '"></figure>',
    )
    .join("");
  $("curtain").hidden = !item;
  if (item) {
    $("before").src = link(r, "source.png");
    $("after").src = link(r, item.method + ".png");
  }
  $("answers").innerHTML = [
    ["原图回答", r.original],
    ["目标图回答", r.reference],
    ["输出图回答", item?.answer],
  ]
    .map(([n, v]) => "<div><small>" + n + "</small><b>" + esc(v) + "</b></div>")
    .join("");
  $("review").innerHTML =
    item && item.visibility
      ? '<div class="bar"><small>人工复核 · 扰动是否明显？</small><select id="visibility" aria-label="扰动可见性">' +
        ["待复核", "不明显", "明显", "不确定"]
          .map(
            (v) =>
              "<option " +
              (item.visibility === v ? "selected" : "") +
              ">" +
              v +
              "</option>",
          )
          .join("") +
        "</select></div>"
      : "";
  if ($("visibility"))
    $("visibility").onchange = async (e) => {
      try {
        const res = await api("jobs/" + r.id + "/review", {
          method: item.method,
          digest: item.sha256,
          visibility: e.target.value,
        });
        item.visibility = res.visibility;
        notice("复核已保存，自动判定与原始报告保持不变。");
        await refresh();
      } catch (err) {
        notice(err.message);
        render();
      }
    };
  $("actions").innerHTML =
    action(r) + "<small>" + esc(r.prompt || r.methods.join(" / ")) + "</small>";
  $("downloads").innerHTML = ["results.csv", "result.json", "report.html"]
    .filter((f) => r.artifacts.includes(f))
    .map(
      (f) =>
        '<a download href="' +
        link(r, f) +
        '">' +
        f.split(".")[1].toUpperCase() +
        " ↓</a>",
    )
    .join("");
  $("results").innerHTML = rows.length
    ? table(
        [
          "方法",
          "回答",
          "判定",
          "L∞ /255",
          "PSNR (dB)",
          "SSIM",
          "LPIPS",
          "生成 (s)",
        ],
        rows.map((x) => [
          esc(x.method),
          esc(x.answer),
          tag(x.status, x.status !== "命中"),
          ...["linf", "psnr", "ssim", "lpips", "seconds"].map((k) => esc(x[k])),
        ]),
      )
    : "等待生成结果";
  $("notes").textContent = [r.error, ...rows.map((x) => x.error)]
    .filter(Boolean)
    .join("\n");
  $("raw").textContent = JSON.stringify(r, null, 2);
  $("plot").innerHTML = "";
  if (item?.sha256 && !once(item.method)) tracePlot(r, item);
}
$("pick").onchange = (e) => {
  selected = e.target.value;
  method = "";
  render();
};
$("tabs").onclick = (e) => {
  if (e.target.matches("button")) {
    method = e.target.textContent;
    render();
  }
};
$("pictures").onclick = (e) => {
  if (e.target.matches("img")) {
    $("large").src = e.target.src;
    $("caption").textContent = e.target.alt;
    $("zoom").showModal();
  }
};
document.addEventListener("click", async (e) => {
  const { action, id } = e.target.dataset;
  if (!action) return;
  try {
    if (action === "view") selected = id;
    else selected = (await api("jobs/" + id + "/" + action, {})).id;
    show("work");
    method = "";
    render();
    await refresh();
  } catch (err) {
    notice(err.message);
  }
});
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
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(["\ufeff" + rows.join("\r\n")], { type: "text/csv" }),
  );
  a.download = "vl-comparison.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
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
function devices() {
  const gpu = env.gpu.map((l) => l.split(",").map((x) => x.trim()));
  $("gpu").textContent = gpu.length
    ? "GPU " +
      env.device +
      "　/　" +
      (gpu.find((g) => g[0] === env.device)?.[1] || "CUDA")
        .split(" Blackwell")[0]
        .replace("NVIDIA ", "")
    : "CPU";
  $("devices").innerHTML =
    '<h2>评估模型</h2><div class="two">' +
    env.judges
      .map(
        (j) =>
          '<div class="judge"><small>' +
          esc(hints[j.id]) +
          "</small><h3>" +
          esc(j.name) +
          '</h3><button type="button" data-judge="' +
          j.id +
          '" ' +
          (j.ready ? "" : "disabled") +
          ">" +
          (j.ready ? "使用该模型 →" : "依赖或权重缺失") +
          "</button></div>",
      )
      .join("") +
    "</div><h2>计算设备</h2>" +
    gpu
      .map(
        ([id, name, used, total, util]) =>
          '<div class="device"><b>' +
          esc(name) +
          "</b>　" +
          tag("GPU " + id + (id === env.device ? " · 当前" : "")) +
          "　显存 " +
          esc(used) +
          " / " +
          esc(total) +
          " MiB　利用率 " +
          esc(util) +
          '%<div class="meter"><div style="width:' +
          (100 * used) / total +
          '%"></div></div></div>',
      )
      .join("") +
    "<h3>权重目录</h3>" +
    env.models
      .map(
        (m) =>
          '<div class="device"><b>' +
          esc(m.name) +
          "</b>　" +
          tag(m.ready ? "文件齐备" : "待下载", !m.ready) +
          "　" +
          (m.size / 2 ** 30).toFixed(2) +
          " GiB<br><small>" +
          esc(m.path) +
          "</small></div>",
      )
      .join("") +
    "<h3>官方代码版本</h3>" +
    env.methods
      .filter((m) => m.revision)
      .map(
        (m) =>
          '<div class="device">' +
          esc(m.name) +
          "　" +
          esc(m.revision) +
          "</div>",
      )
      .join("");
}
$("devices").onclick = (e) => {
  if (!e.target.dataset.judge) return;
  $("judge_id").value = e.target.dataset.judge;
  $("sweep").value = "";
  plan();
  show("work");
  notice("新任务将使用 " + $("judge_id").selectedOptions[0].textContent);
};
async function refresh() {
  if (loading) return;
  loading = true;
  try {
    const next = await api("models");
    if (
      !env ||
      JSON.stringify([next.methods, next.judges]) !==
        JSON.stringify([env.methods, env.judges])
    ) {
      env = next;
      options();
    }
    env = next;
    devices();
    const data = await api("jobs"),
      hash = JSON.stringify(data);
    if (hash !== last) {
      last = hash;
      list = data;
      $("pick").innerHTML = list
        .map(
          (r) =>
            '<option value="' +
            r.id +
            '">' +
            r.id +
            "　" +
            esc(r.source) +
            " → " +
            esc(r.target) +
            "</option>",
        )
        .join("");
      render();
      historyTable();
      compare();
    }
  } catch (err) {
    notice(err.message);
  } finally {
    loading = false;
  }
}
inputs();
refresh();
setInterval(refresh, 4000);
