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
  const form = $("demoForm"),
    history = $("demoHistory"),
    status = $("demoStatus"),
    cancel = $("demoCancel"),
    submit = $("demoSubmit");
  let version = 0,
    timer;
  function fields(c = {}) {
    const row = data[mode][selector.selectedIndex];
    const method = c.method || row.method;
    const num = (key, label, value, min, max, step = 1) =>
      "<label>" +
      label +
      '<input required type="number" name="' +
      key +
      '" value="' +
      (c[key] ?? value) +
      '" min="' +
      min +
      '" max="' +
      max +
      '" step="' +
      step +
      '"></label>';
    const list = (key, label, values, value) =>
      "<label>" +
      label +
      '<select name="' +
      key +
      '">' +
      Object.entries(values)
        .map(
          ([k, v]) =>
            '<option value="' +
            k +
            '" ' +
            (k === String(c[key] ?? value) ? "selected" : "") +
            ">" +
            v +
            "</option>",
        )
        .join("") +
      "</select></label>";
    const methods = [
      "FOA-Attack",
      "AnyAttack",
      "IAU-FOA-2",
      "MPC-CLIP",
      "M-Attack",
      "MI-FGSM",
    ];
    $("demoParams").innerHTML =
      (mode
        ? list(
            "gap",
            "交换距离",
            { 1: "相邻字母", 2: "间隔 1 个字母", 3: "间隔 2 个字母" },
            "1",
          ) +
          list(
            "selection",
            "候选文本相似度",
            { min: "最低相似度", max: "最高相似度" },
            "min",
          ) +
          num("steps", "扩散步数", 25, 5, 50) +
          num("cfg", "引导强度 CFG", 7.5, 1, 15, 0.1)
        : list(
            "method",
            "生成方法",
            Object.fromEntries(methods.map((m) => [m, m])),
            method,
          ) +
          num("eps", "扰动上限 ε / 255", 16, 1, 32) +
          (method === "AnyAttack"
            ? ""
            : num("steps", "迭代步数", 20, 1, 300) +
              num("alpha", "步长 α / 255", 1, 0.1, 16, 0.1)) +
          (["MPC-CLIP", "MI-FGSM"].includes(method)
            ? list(
                "backbone",
                "CLIP 编码器",
                { B32: "B/32", B16: "B/16" },
                "B32",
              )
            : "") +
          (method === "MI-FGSM"
            ? num("decay", "动量衰减", 1, 0, 1, 0.01)
            : "")) +
      (!mode && ["AnyAttack", "MI-FGSM"].includes(method)
        ? ""
        : num("seed", "随机种子", 2023, 0, 2147483647));
    $("demoHint").textContent = mode
      ? "两组使用相同种子。交换距离决定主体词中哪两个字母可互换。"
      : method === "AnyAttack"
        ? "预训练解码器单次生成，仅调节扰动上限。"
        : "固定原图和目标图，按上方参数重新生成扰动。";
    if (!mode) form.elements.method.onchange = () => fields(values());
  }
  function values() {
    return Object.fromEntries(
      [...new FormData(form)].map(([k, v]) => [
        k,
        ["method", "selection", "backbone"].includes(k) ? v : Number(v),
      ]),
    );
  }
  function active(s) {
    return ["running", "queued", "stopping"].includes(s);
  }
  function lock(b) {
    submit.disabled = b;
    $("demoParams").disabled = b;
    cancel.hidden = !b;
  }
  function reset() {
    clearTimeout(timer);
    lock(false);
    cancel.hidden = true;
    status.textContent = "";
    return ++version;
  }
  function error(e) {
    lock(false);
    status.textContent = e.message;
  }
  async function poll(id, t) {
    if (t !== version) return;
    try {
      const j = await api("demos/" + id);
      if (t !== version) return;
      const busy = active(j.state);
      lock(busy);
      cancel.disabled = j.state === "stopping";
      const text = state[j.state] || j.state;
      status.textContent = [
        text,
        j.error || (j.state === "running" ? j.stage : ""),
        j.state === "running" && j.total ? j.current + " / " + j.total : "",
      ]
        .filter(Boolean)
        .join(" · ");
      const item = history.selectedOptions[0];
      item.textContent = item.textContent.split(" · ")[0] + " · " + text;
      if (busy) timer = setTimeout(() => poll(id, t), 1200);
      else if (j.state === "done" && j.result) render(j);
    } catch (e) {
      if (t === version) error(e);
    }
  }
  function openRecord() {
    const t = reset();
    render();
    const id = history.value;
    fields(id ? JSON.parse(history.selectedOptions[0].dataset.cfg) : {});
    if (id) poll(id, t);
  }
  function addJob(j) {
    const o = new Option(
      new Date(j.created * 1000).toLocaleString() + " · " + state[j.state],
      j.id,
    );
    o.dataset.cfg = JSON.stringify(j.config);
    history.add(o);
  }
  async function setup() {
    const t = reset();
    render();
    fields();
    history.replaceChildren(new Option("原始示例", ""));
    try {
      const jobs = await api("demos");
      if (t !== version) return;
      for (const j of jobs)
        if (
          j.config.direction === (mode ? "prompt" : "caption") &&
          j.config.example === selector.selectedIndex
        )
          addJob(j);
      if (
        history.options[1] &&
        jobs.some((j) => j.id === history.options[1].value && active(j.state))
      ) {
        history.selectedIndex = 1;
        openRecord();
      }
    } catch (e) {
      if (t === version) error(e);
    }
  }
  history.onchange = openRecord;
  form.onsubmit = async (e) => {
    e.preventDefault();
    const config = {
      direction: mode ? "prompt" : "caption",
      example: selector.selectedIndex,
      ...values(),
    };
    const t = reset();
    lock(true);
    cancel.disabled = true;
    status.textContent = "正在提交…";
    try {
      const { id } = await api("demos", config);
      if (t !== version) return;
      addJob({ id, created: Date.now() / 1000, config, state: "queued" });
      history.value = id;
      render();
      poll(id, t);
    } catch (e) {
      if (t === version) error(e);
    }
  };
  cancel.onclick = async () => {
    const t = version;
    cancel.disabled = true;
    try {
      await api("jobs/" + history.value + "/cancel", {});
    } catch (e) {
      if (t === version) status.textContent = e.message;
    }
  };
  function render(job) {
    const c = job?.config || {};
    const base = job ? "/api/demos/" + job.id + "/files/" : "/examples/";
    const row = job?.result || data[mode][selector.selectedIndex];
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
      ? "Stable Diffusion 1.5 · 512 × 512 · 种子 " +
        (c.seed ?? 2023) +
        " · " +
        (c.steps ?? 25) +
        " 步 · CFG " +
        (c.cfg ?? 7.5)
      : "Qwen2.5-VL-3B · Imagenette · " +
        row.prompt +
        (job
          ? " · ε " +
            c.eps +
            "/255" +
            (c.method === "AnyAttack"
              ? ""
              : " · " + c.steps + " 步 · α " + c.alpha + "/255")
          : "");
    const notes = mode
      ? "交换主体词内两个字母（距离 " +
        (c.gap ?? 1) +
        "）。从 " +
        row.count +
        " 个候选中选取 CLIP 文本余弦相似度" +
        (c.selection === "max" ? "最高" : "最低") +
        "的一项（" +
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
      (job
        ? "<small>本次生成 · " + esc(job.id.slice(0, 10)) + "</small>"
        : "<small>原始示例</small>") +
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
          const src = base + encodeURIComponent(item.file);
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
      '</p><small>仅检查英文描述中的完整单词，可能遗漏同义表达。请结合图片判断。点击图片可查看原尺寸。　<a download href="' +
      base +
      (job ? "result" : mode ? "prompt" : "caption") +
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
              (mode ? r.source + " · 原始提示" : r.method + " · " + r.source),
            i,
          ),
      ),
    );
    $("demoRefs").innerHTML =
      "<p>" +
      (mode
        ? "本地示例采用字符交换基线，未复现论文的搜索算法。"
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
    setup();
  }
  selector.onchange = setup;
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
