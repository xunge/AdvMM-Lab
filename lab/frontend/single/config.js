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
  renderChooser(
    "methods",
    env.methods.filter((m) => m.engine === "official").map((m) => m.name),
  );
  initGuide();
  plan();
}
const hints = {
  qwen25: "3B · 中文分类",
  qwen3: "32B · 显存不足时部分加载至 CPU",
  qwen3_2b: "2B · 轻量 Qwen3",
  smol: "500M · 推荐英文分类和英文标签",
  intern: "1B · InternVL3",
};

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
const once = (name) => env?.methods.find((m) => m.name === name)?.once;
const usesClip = (name) => env?.methods.find((m) => m.name === name)?.clip;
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
  syncChooser("methods");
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
    paper: env.methods
      .filter((m) => m.engine === "official")
      .map((m) => m.name),
    recent: ["IAU-FOA", "MPCAttack", "V-Attack"],
    iau: ["IAU-FOA", "IAU-FOA-2"],
    mpc: ["MPCAttack", "MPC-CLIP"],
    value: ["V-Attack", "V-Align"],
    controls: ["FGSM", "PGD", "MI-FGSM", "Gaussian"],
    transfer: ["DI-FGSM", "TI-FGSM", "NI-FGSM", "BSR-CLIP", "V-Align"],
    local: ["M-single", "FOA-single"],
  };
  apply(
    {
      question: $("question").value,
      steps: {
        recent: 20,
        iau: 20,
        mpc: 20,
        value: 20,
        quick: 10,
        paper: 300,
        controls: 40,
        transfer: 40,
        local: 50,
      }[key],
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
