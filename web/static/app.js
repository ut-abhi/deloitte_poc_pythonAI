const $ = (sel) => document.querySelector(sel);

function setStatus(msg, cls = "") {
  const el = $("#status");
  el.textContent = msg;
  el.className = "status " + cls;
}

function parseUrls(text) {
  return text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
}

async function loadDefaults() {
  setStatus("Loading…");
  try {
    const r = await fetch("/api/defaults");
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    $("#urls").value = (d.urls || []).join("\n");
    setStatus("Loaded.", "ok");
  } catch (e) {
    setStatus("Could not load list.", "error");
  }
}

function renderResults(data) {
  $("#empty").classList.add("hidden");
  const wrap = $("#results");
  wrap.innerHTML = "";

  const s = data.stats || {};
  const meta = $("#meta");
  const ok = s.succeeded ?? 0;
  const fail = s.failed ?? 0;
  meta.innerHTML = `<span><strong>${ok}</strong> ready</span>${fail ? ` · <span><strong>${fail}</strong> skipped</span>` : ""}`;
  meta.classList.remove("hidden");

  (data.results || []).forEach((r) => {
    const card = document.createElement("article");
    card.className = "card";
    if (r.ok) {
      const bullets = (r.bullets || [])
        .slice(0, 5)
        .map((b) => `<li>${escapeHtml(b)}</li>`)
        .join("");
      card.innerHTML = `
        <div class="card-header">
          <div>
            <p class="card-title">${escapeHtml(r.title || "Untitled")}</p>
            <p class="card-url">${escapeHtml(r.url)}</p>
          </div>
          <span class="badge ok">Done</span>
        </div>
        <div class="summary-block">
          <h3>Summary (~${r.word_count ?? 0} words)</h3>
          <p>${escapeHtml(r.summary)}</p>
        </div>
        <div class="bullets">
          <h3>Key points</h3>
          <ul>${bullets}</ul>
        </div>
      `;
    } else {
      card.innerHTML = `
        <div class="card-header">
          <div><p class="card-title">${escapeHtml(r.url)}</p></div>
          <span class="badge fail">Skipped</span>
        </div>
        <p class="card-error">${escapeHtml(r.error || "Unavailable")}</p>
      `;
    }
    wrap.appendChild(card);
  });
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

async function runAnalysis() {
  const urls = parseUrls($("#urls").value);
  if (!urls.length) {
    setStatus("Add at least one URL.", "error");
    return;
  }

  $("#btn-run").disabled = true;
  setStatus("Working…");
  $("#results").innerHTML = "";
  $("#meta").classList.add("hidden");
  $("#empty").classList.remove("hidden");

  try {
    const r = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ urls }),
    });
    const text = await r.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      throw new Error(text || r.statusText);
    }
    if (!r.ok) {
      const msg =
        typeof data.detail === "string"
          ? data.detail
          : Array.isArray(data.detail)
            ? data.detail.map((x) => x.msg || JSON.stringify(x)).join("; ")
            : data.message || text;
      throw new Error(msg);
    }
    renderResults(data);
    const st = data.stats || {};
    if (st.failed) {
      setStatus("Finished.", "ok");
    } else {
      setStatus("Finished.", "ok");
    }
  } catch (e) {
    setStatus("Error: " + e.message, "error");
    $("#empty").classList.remove("hidden");
  } finally {
    $("#btn-run").disabled = false;
  }
}

$("#btn-run").addEventListener("click", runAnalysis);
$("#btn-load").addEventListener("click", loadDefaults);

loadDefaults().catch(() => {});
