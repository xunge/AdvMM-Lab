"use strict";
const defenses = {
  raw: "无处理",
  csr: "CSR · 频谱校正",
  ttc: "TTC · 测试时反击",
  jpeg: "JPEG · 75",
  median: "中值滤波 · 3×3",
  resize: "缩放 · 112 px",
};
const modelLabels = {
  intern: "InternVL3 1B",
  smol: "SmolVLM 500M",
  qwen25: "Qwen2.5 3B",
  qwen3: "Qwen3 32B",
  qwen3_2b: "Qwen3 2B",
};
let datasets = {},
  cnClasses = {};
const datasetName = (c) => datasets[c.dataset || "cifar10"]?.name || c.dataset;
async function loadCatalog() {
  const id = $("corpusSelect").value;
  const data = await api("corpus?dataset=" + id);
  if (id !== $("corpusSelect").value) return;
  catalog = data;
  cnClasses = datasets[id].labels;
  galleryPage = 0;
  $("datasetInfo").textContent =
    datasets[id].resolution + " · " + data.length + " 对";
  $("classFilter").innerHTML =
    '<option value="">全部类别</option>' +
    Object.entries(cnClasses)
      .map(([k, v]) => '<option value="' + k + '">' + esc(v) + "</option>")
      .join("");
  gallery();
}
$("corpusSelect").onchange = () => {
  $("dataset").value = $("corpusSelect").value;
  loadCatalog().catch((e) => notice(e.message));
};
let catalog = [],
  galleryPage = 0,
  studies = [],
  studyId = "",
  record = null,
  rowPage = 0,
  refreshing = false;

const thumb = (i, ds = $("corpusSelect").value) =>
  "/api/corpus/" + i + ".png?dataset=" + (ds || "cifar10");
function gallery() {
  const all = catalog.filter(
    (x) => !$("classFilter").value || x.source === $("classFilter").value,
  );
  const start = galleryPage * 10;
  $("gallery").innerHTML = all
    .slice(start, start + 10)
    .map(
      (p) =>
        '<button class="pair" data-pair="' +
        p.id +
        '"><div class="two"><img src="' +
        thumb(p.src) +
        '" alt="' +
        p.source +
        '"><img src="' +
        thumb(p.tgt) +
        '" alt="' +
        p.target +
        '"></div><div class="bar"><b>' +
        cnClasses[p.source] +
        " → " +
        cnClasses[p.target] +
        "</b><small>#" +
        String(p.id).padStart(3, "0") +
        "</small></div></button>",
    )
    .join("");
  $("prev").disabled = !galleryPage;
  $("next").disabled = start + 10 >= all.length;
  $("paging").textContent =
    start +
    1 +
    " – " +
    Math.min(start + 10, all.length) +
    " / " +
    all.length +
    "　选择图像对可载入单样本实验";
}
$("classFilter").onchange = () => {
  galleryPage = 0;
  gallery();
};
$("prev").onclick = () => {
  galleryPage--;
  gallery();
};
$("next").onclick = () => {
  galleryPage++;
  gallery();
};
$("gallery").onclick = (e) => {
  const b = e.target.closest("[data-pair]");
  if (!b) return;
  const p = catalog.find((x) => x.id === +b.dataset.pair);
  img.splice(
    0,
    2,
    { url: thumb(p.src), label: p.source },
    { url: thumb(p.tgt), label: p.target },
  );
  $("question").value = "english";
  inputs();
  show("work");
  notice("已载入样本 #" + p.id + "，评估问题已切换为英文分类。");
};
$("manifest").onclick = () =>
  saveFile(
    $("corpusSelect").value + "-pairs.csv",
    "\ufeffid,source,target,source_index,target_index\n" +
      catalog
        .map((x) => [x.id, x.source, x.target, x.src, x.tgt].join(","))
        .join("\n"),
    "text/csv",
  );
