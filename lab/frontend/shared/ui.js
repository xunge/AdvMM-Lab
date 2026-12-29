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
  examples: ["双向生成示例", "选择案例并调节参数，实时生成两组结果。每次运行独立保存。"],
  guide: ["方法说明", "按生成原理查阅参考论文、原始数据集与本地实现差异。"],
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
function saveFile(filename, body, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([body], { type }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
