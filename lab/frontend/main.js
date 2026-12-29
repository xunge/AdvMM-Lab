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
