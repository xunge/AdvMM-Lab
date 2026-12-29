function boxes(id, options, checked) {
  $(id).innerHTML = options
    .map(
      ([k, v, disabled]) =>
        '<label class="option"><input type="checkbox" value="' +
        esc(k) +
        '" ' +
        (disabled ? "disabled" : checked.includes(k) ? "checked" : "") +
        ">" +
        esc(v) +
        "</label>",
    )
    .join("");
}
const checked = (id) =>
  Array.from($(id).querySelectorAll("input:checked"), (x) => x.value);
function setupStudy() {
  boxes(
    "evaluators",
    env.judges.map((j) => [j.id, j.name, !j.ready]),
    ["intern"],
  );
  renderChooser("generators", ["FGSM"]);
  boxes("defenses", Object.entries(defenses).slice(1), ["jpeg"]);
  boxes(
    "budgets",
    [2, 4, 8, 12, 16, 32].map((n) => [n, n]),
    [4, 8, 16],
  );
  estimate();
}
function studyCfg() {
  return {
    dataset: $("dataset").value,
    count: +$("count").value,
    methods: checked("generators"),
    judges: checked("evaluators"),
    budgets: checked("budgets").map(Number),
    defenses: checked("defenses"),
    backbone: $("encoder").value,
    steps: +$("iterations").value,
    seed: +$("randomSeed").value,
    alpha: +$("stepSize").value,
    decay: +$("studyDecay").value,
    clusters: +$("studyClusters").value,
    seed_origin: +$("seedOrigin").value,
  };
}
function estimate() {
  const c = studyCfg(),
    n = c.count * c.methods.length * c.budgets.length;
  $("estimate").textContent =
    n +
    " 张生成图 · " +
    (2 * c.count + n) * c.judges.length * (1 + c.defenses.length) +
    " 次分类（含基线）";
  const incompatible =
    c.backbone === "B16" && c.methods.includes("AnyAttack-mini");
  if (incompatible) $("estimate").textContent += " · mini 仅支持 B/32";
  $("submitStudy").disabled = incompatible || !n || !c.judges.length;
}
$("studyForm").oninput = estimate;
$("studyForm").onsubmit = async (e) => {
  e.preventDefault();
  $("submitStudy").disabled = true;
  try {
    studyId = (await api("studies", studyCfg())).id;
    await updateStudy();
    notice("批量评测已提交，关闭页面不会中止任务。");
  } catch (err) {
    notice(err.message);
  } finally {
    estimate();
  }
};
function currentStudy() {
  return studies.find((r) => r.id === studyId);
}
$("loadConfig").onclick = () => {
  applyStudy(currentStudy()?.config);
};
function applyStudy(c) {
  if (!c) return;
  for (const [id, key] of Object.entries({
    dataset: "dataset",
    count: "count",
    iterations: "steps",
    encoder: "backbone",
    randomSeed: "seed",
    stepSize: "alpha",
    studyDecay: "decay",
    studyClusters: "clusters",
    seedOrigin: "seed_origin",
  }))
    $(id).value =
      c[key] ??
      { clusters: 6, decay: 1, seed_origin: 0, dataset: "cifar10" }[key];
  for (const [id, key] of Object.entries({
    evaluators: "judges",
    generators: "methods",
    budgets: "budgets",
    defenses: "defenses",
  })) {
    for (const x of $(id).querySelectorAll("input"))
      x.checked = !x.disabled && c[key].map(String).includes(x.value);
  }
  syncChooser("generators");
  estimate();
  notice("已复制配置，提交后生成新记录。");
}
function studyLabel(r) {
  return (
    datasetName(r.config) +
    "　·　" +
    r.id +
    "　·　" +
    r.config.count +
    " 对 / " +
    r.config.methods.join("、")
  );
}
function progress() {
  const r = currentStudy();
  $("loadConfig").disabled = $("openResults").disabled = !r;
  $("studyProgress").innerHTML = r
    ? '<div class="bar"><strong>' +
      esc(r.config.methods.join(" / ")) +
      "</strong>" +
      tag(state[r.state]) +
      "</div><p>" +
      esc(r.config.judges.map((j) => modelLabels[j]).join("、")) +
      '</p><div class="meter"><div style="width:' +
      Math.round(((r.current || 0) * 100) / (r.total || 1)) +
      '%"></div></div><div class="bar"><small>' +
      esc(r.status || state[r.state]) +
      "　" +
      (r.current || 0) +
      " / " +
      (r.total || "—") +
      "</small><small>" +
      (r.seconds || 0) +
      " s</small></div><p>" +
      esc(r.error || "") +
      "</p>"
    : "尚无批量评测";
  $("studyHistory").innerHTML = table(
    ["编号", "测试集", "样本", "预算 /255", "状态", "操作"],
    studies.map((s) => [
      '<button class="link" data-select="' + s.id + '">' + s.id + "</button>",
      esc(datasetName(s.config)),
      s.config.count,
      s.config.budgets.join(" / "),
      tag(state[s.state]),
      s.id.startsWith("b-") && ["running", "queued"].includes(s.state)
        ? '<button data-stop="' + s.id + '">取消</button>'
        : '<button data-result="' + s.id + '">分析</button>',
    ]),
  );
}
$("openResults").onclick = () => show("analysis");
$("studyHistory").onclick = async (e) => {
  const { select, stop, result } = e.target.dataset;
  if (stop) {
    try {
      await api("jobs/" + stop + "/cancel", {});
      await updateStudy();
    } catch (err) {
      notice(err.message);
    }
  }
  if (select) {
    studyId = select;
    progress();
  }
  if (result) {
    studyId = result;
    show("analysis");
  }
};
$("studyPick").onchange = () => {
  studyId = $("studyPick").value;
  rowPage = 0;
  updateStudy();
};
let pendingPlan = null;
let pendingStudy = false;
async function updateStudy() {
  if (!["analysis", "bench", "corpus"].includes(page)) return;
  if (refreshing) {
    pendingStudy = true;
    return;
  }
  refreshing = true;
  try {
    if (!Object.keys(datasets).length) {
      datasets = await api("datasets");
      for (const id of ["corpusSelect", "dataset"])
        $(id).innerHTML = Object.entries(datasets)
          .map(
            ([k, s]) =>
              '<option value="' +
              k +
              '" ' +
              (s.ready ? "" : "disabled") +
              ">" +
              esc(s.name) +
              "</option>",
          )
          .join("");
    }
    if (page === "corpus" && !catalog.length) await loadCatalog();
    if (page === "corpus") return;
    if (!env) env = await api("models");
    if (!$("evaluators").children.length) setupStudy();
    studies = await api("studies");
    if (pendingPlan) {
      applyStudy(pendingPlan);
      pendingPlan = null;
    }
    if (!currentStudy())
      studyId =
        studies.find((s) => s.state === "done" && s.config.count === 100)?.id ||
        studies[0]?.id ||
        "";
    progress();
    if (page !== "analysis") return;
    $("studyPick").innerHTML = studies
      .map(
        (r) =>
          '<option value="' + r.id + '">' + esc(studyLabel(r)) + "</option>",
      )
      .join("");
    $("studyPick").value = studyId;
    const data = studyId ? await api("studies/" + studyId) : null;
    if (data && data.id !== studyId) return;
    if (record?.id !== studyId) {
      rowPage = 0;
      $("only").value = "";
      for (const id of Object.values(filters)) $(id).value = "";
    }
    record = data;
    draw();
  } catch (err) {
    notice(err.message);
  } finally {
    refreshing = false;
    if (pendingStudy) {
      pendingStudy = false;
      updateStudy();
    }
  }
}
window.addEventListener("pagechange", updateStudy);
setInterval(() => {
  if (
    page === "bench" ||
    (page === "analysis" &&
      (!record || ["running", "queued"].includes(record.state)))
  )
    updateStudy();
}, 5000);
