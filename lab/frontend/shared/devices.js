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
