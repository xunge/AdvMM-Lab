$("position").oninput = (e) =>
  document
    .querySelector(".wipe")
    .style.setProperty("--pos", e.target.value + "%");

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
