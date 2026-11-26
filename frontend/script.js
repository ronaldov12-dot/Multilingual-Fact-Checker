const API_BASE =
  window.location.protocol === "file:"
    ? "http://127.0.0.1:8000"
    : window.location.origin;

const LANG_NAMES = {
  en: "English",
  ta: "Tamil",
  hi: "Hindi",
  mixed: "Mixed",
  unknown: "Unknown",
};

let cachedClaims = [];
let cachedFacts = [];
let activeClusterId = null;

function langName(code) {
  return LANG_NAMES[code] || (code || "unknown").toUpperCase();
}

function showToast(message) {
  const el = document.getElementById("toast-banner");
  el.textContent = message;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 6000);
}

function makeBadge(verdict) {
  const v = (verdict || "unverified").toLowerCase();
  const span = document.createElement("span");
  span.className = `badge badge-${v}`;
  span.textContent = v.toUpperCase();
  return span;
}

async function apiFetch(path, options = {}) {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const errData = await resp.json();
      detail = errData.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return resp.json();
}

async function refreshHealthAndAnalytics() {
  const statusEl = document.getElementById("api-status");
  try {
    const [health, analytics] = await Promise.all([
      apiFetch("/health"),
      apiFetch("/analytics"),
    ]);
    statusEl.textContent = `Online • ${health.embedding_model.split("/").pop()}`;
    statusEl.className = "status-pill status-online";

    document.getElementById("kpi-facts").textContent = analytics.total_facts;
    document.getElementById("kpi-claims").textContent = analytics.total_claims;
    document.getElementById("kpi-clusters").textContent = analytics.total_clusters;
    document.getElementById("kpi-languages").textContent = Object.keys(
      analytics.language_counts || {}
    ).length;

    renderAnalyticsCharts(analytics);
  } catch (err) {
    statusEl.textContent = "Backend Offline";
    statusEl.className = "status-pill status-offline";
  }
}

function renderBarGroup(containerId, entries) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  if (!entries.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No data yet.";
    container.appendChild(p);
    return;
  }
  const maxVal = Math.max(...entries.map(([, val]) => val), 1);
  for (const [label, val] of entries) {
    const row = document.createElement("div");
    row.className = "bar-row";

    const nameEl = document.createElement("span");
    nameEl.textContent = label;

    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${Math.round((val / maxVal) * 100)}%`;
    track.appendChild(fill);

    const countEl = document.createElement("strong");
    countEl.textContent = String(val);

    row.append(nameEl, track, countEl);
    container.appendChild(row);
  }
}

function renderAnalyticsCharts(analytics) {
  const verdictEntries = Object.entries(analytics.verdict_counts || {}).map(
    ([k, v]) => [k.toUpperCase(), v]
  );
  const langEntries = Object.entries(analytics.language_counts || {}).map(
    ([k, v]) => [langName(k), v]
  );
  const channelEntries = Object.entries(analytics.channel_counts || {}).map(
    ([k, v]) => [k.toUpperCase(), v]
  );
  const timelineEntries = (analytics.timeline || []).map((pt) => [
    `${pt.date} (${langName(pt.language)})`,
    pt.count,
  ]);

  renderBarGroup("chart-verdicts", verdictEntries);
  renderBarGroup("chart-languages", langEntries);
  renderBarGroup("chart-channels", channelEntries);
  renderBarGroup("chart-timeline", timelineEntries);
}

function renderVerdictResult(res) {
  const root = document.getElementById("verdict-result");
  root.innerHTML = "";
  root.classList.remove("hidden");

  const card = document.createElement("div");
  card.className = "verdict-card";

  const header = document.createElement("div");
  header.className = "verdict-header";

  const left = document.createElement("div");
  left.appendChild(makeBadge(res.verdict));

  const meta = document.createElement("span");
  meta.style.marginLeft = "0.75rem";
  meta.style.fontWeight = "600";
  meta.textContent = `Confidence: ${(res.confidence * 100).toFixed(1)}% • Language: ${langName(res.detected_language)}`;
  left.appendChild(meta);

  header.appendChild(left);
  if (res.auto_learned_fact) {
    const autoNote = document.createElement("span");
    autoNote.className = "badge badge-true";
    autoNote.textContent = "Auto-learned from live RSS";
    header.appendChild(autoNote);
  }
  card.appendChild(header);

  const expl = document.createElement("p");
  expl.textContent = res.explanation;
  card.appendChild(expl);

  const grid = document.createElement("div");
  grid.className = "verdict-grid";

  const factBox = document.createElement("div");
  factBox.className = "sub-box";
  const factTitle = document.createElement("h4");
  factTitle.textContent = "Matched Verified Fact";
  factBox.appendChild(factTitle);
  if (res.matched_fact) {
    const p1 = document.createElement("p");
    p1.textContent = `[${langName(res.matched_fact.language)}] ${res.matched_fact.claim}`;
    const p2 = document.createElement("p");
    p2.style.marginTop = "0.4rem";
    const link = document.createElement("a");
    link.href = res.matched_fact.source_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = `${res.matched_fact.source_name} (Similarity: ${res.matched_fact.similarity_score})`;
    p2.appendChild(link);
    factBox.append(p1, p2);
  } else {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No pre-verified fact in the local KB exceeded the similarity threshold.";
    factBox.appendChild(p);
  }

  const clusterBox = document.createElement("div");
  clusterBox.className = "sub-box";
  const clusterTitle = document.createElement("h4");
  clusterTitle.textContent = "Rumor Cluster Tracking";
  clusterBox.appendChild(clusterTitle);
  const cp = document.createElement("p");
  if (res.cluster_id) {
    cp.textContent = `${res.cluster_id} • ${res.cluster_claim_count} report(s) (${res.is_new_cluster ? "New cluster created" : "Grouped with existing cluster"})`;
  } else {
    cp.textContent = "Not logged (tracking disabled for this check).";
  }
  clusterBox.appendChild(cp);

  grid.append(factBox, clusterBox);
  card.appendChild(grid);

  if (res.live_evidence && res.live_evidence.length > 0) {
    const liveWrap = document.createElement("div");
    liveWrap.className = "evidence-list";
    const h4 = document.createElement("h4");
    h4.style.marginTop = "0.75rem";
    h4.textContent = "Live Evidence Retrieved (Fact-Check RSS / News / Wikipedia)";
    liveWrap.appendChild(h4);

    for (const item of res.live_evidence) {
      const box = document.createElement("div");
      box.className = "evidence-item";
      const top = document.createElement("div");
      if (item.inferred_verdict) {
        top.appendChild(makeBadge(item.inferred_verdict));
      }
      const link = document.createElement("a");
      link.href = item.source_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.style.marginLeft = item.inferred_verdict ? "0.5rem" : "0";
      link.style.fontWeight = "600";
      link.textContent = item.title;
      top.appendChild(link);

      const metaLine = document.createElement("div");
      metaLine.className = "muted";
      metaLine.style.margin = "0.25rem 0";
      metaLine.textContent = `${item.source_name} • ${item.provider} • Similarity: ${item.similarity_score}`;

      const snip = document.createElement("p");
      snip.textContent = item.snippet;

      box.append(top, metaLine, snip);
      liveWrap.appendChild(box);
    }
    card.appendChild(liveWrap);
  }

  if (res.related_evidence && res.related_evidence.length > 0) {
    const relWrap = document.createElement("div");
    relWrap.className = "evidence-list";
    const h4 = document.createElement("h4");
    h4.style.marginTop = "0.75rem";
    h4.textContent = "Closest Local FAISS Matches";
    relWrap.appendChild(h4);

    for (const item of res.related_evidence) {
      const box = document.createElement("div");
      box.className = "evidence-item";
      const top = document.createElement("div");
      top.appendChild(makeBadge(item.verdict));

      const title = document.createElement("span");
      title.style.marginLeft = "0.5rem";
      title.style.fontWeight = "600";
      title.textContent = item.claim;
      top.appendChild(title);

      const metaLine = document.createElement("div");
      metaLine.className = "muted";
      metaLine.style.marginTop = "0.25rem";
      metaLine.textContent = `${item.source_name} • ${langName(item.language)} • Similarity: ${item.similarity_score}`;

      box.append(top, metaLine);
      relWrap.appendChild(box);
    }
    card.appendChild(relWrap);
  }

  root.appendChild(card);
}

function renderClaimsTable() {
  const verdictFilter = document.getElementById("filter-claim-verdict").value;
  const langFilter = document.getElementById("filter-claim-lang").value;
  const tbody = document.getElementById("claims-tbody");
  tbody.innerHTML = "";

  const rows = cachedClaims.filter((c) => {
    if (verdictFilter !== "all" && c.verdict !== verdictFilter) return false;
    if (langFilter !== "all" && c.language !== langFilter) return false;
    return true;
  });

  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "muted";
    td.textContent = "No claims match the current filter.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const cl of rows) {
    const tr = document.createElement("tr");
    const cells = [
      cl.submitted_at,
      langName(cl.language),
      null,
      String(cl.similarity_score),
      cl.source_channel,
      cl.cluster_id,
      cl.text,
    ];
    cells.forEach((val, idx) => {
      const td = document.createElement("td");
      if (idx === 2) {
        td.appendChild(makeBadge(cl.verdict));
      } else {
        td.textContent = val;
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
}

async function loadClaims() {
  cachedClaims = await apiFetch("/claims/recent?limit=200");
  renderClaimsTable();
}

async function loadClusters() {
  const clusters = await apiFetch("/clusters?limit=100");
  const tbody = document.getElementById("clusters-tbody");
  tbody.innerHTML = "";

  for (const c of clusters) {
    const tr = document.createElement("tr");
    tr.className = "clickable-row";
    tr.addEventListener("click", () => openClusterDetail(c.cluster_id));

    const langs = Object.entries(c.language_counts || {})
      .map(([k, v]) => `${langName(k)} (${v})`)
      .join(", ");

    const cols = [
      c.cluster_id,
      null,
      String(c.claim_count),
      langs || langName(c.primary_language),
      c.representative_claim,
      c.last_seen_at.slice(0, 10),
    ];
    cols.forEach((val, idx) => {
      const td = document.createElement("td");
      if (idx === 1) {
        td.appendChild(makeBadge(c.verdict));
      } else {
        td.textContent = val;
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
}

async function openClusterDetail(clusterId) {
  activeClusterId = clusterId;
  const detail = await apiFetch(`/clusters/${encodeURIComponent(clusterId)}`);
  const card = document.getElementById("cluster-detail-card");
  card.classList.remove("hidden");
  document.getElementById("cluster-detail-title").textContent =
    `${detail.cluster_id} — ${detail.claim_count} Report(s)`;

  const factDiv = document.getElementById("cluster-detail-fact");
  factDiv.innerHTML = "";
  if (detail.matched_fact) {
    const p = document.createElement("p");
    p.style.marginBottom = "0.75rem";
    p.textContent = `Linked Fact-Check: ${detail.matched_fact.claim} (${detail.matched_fact.source_name})`;
    factDiv.appendChild(p);
  }

  const tbody = document.getElementById("cluster-variants-tbody");
  tbody.innerHTML = "";
  for (const cl of detail.claims) {
    const tr = document.createElement("tr");
    for (const val of [
      cl.submitted_at,
      langName(cl.language),
      cl.source_channel,
      String(cl.similarity_score),
      cl.text,
    ]) {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  card.scrollIntoView({ behavior: "smooth" });
}

function renderFactsTable() {
  const query = document.getElementById("filter-fact-search").value.trim().toLowerCase();
  const verdictFilter = document.getElementById("filter-fact-verdict").value;
  const tbody = document.getElementById("facts-tbody");
  tbody.innerHTML = "";

  const rows = cachedFacts.filter((f) => {
    if (verdictFilter !== "all" && f.verdict !== verdictFilter) return false;
    if (query) {
      const hay = `${f.claim} ${f.source_name} ${f.category} ${f.id}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "muted";
    td.textContent = "No verified facts match your search.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const f of rows) {
    const tr = document.createElement("tr");
    const cols = [
      f.id,
      langName(f.language),
      null,
      f.category,
      f.claim,
      f.source_name,
      f.published_date,
    ];
    cols.forEach((val, idx) => {
      const td = document.createElement("td");
      if (idx === 2) {
        td.appendChild(makeBadge(f.verdict));
      } else {
        td.textContent = val;
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
}

async function loadFacts() {
  cachedFacts = await apiFetch("/facts?limit=500");
  renderFactsTable();
}

async function refreshAllData() {
  await Promise.all([
    refreshHealthAndAnalytics(),
    loadClaims(),
    loadClusters(),
    loadFacts(),
  ]);
  if (activeClusterId) {
    try {
      await openClusterDetail(activeClusterId);
    } catch (_) {
      activeClusterId = null;
    }
  }
}

async function triggerLiveIngest(buttonEl) {
  const orig = buttonEl.textContent;
  buttonEl.disabled = true;
  buttonEl.textContent = "Syncing RSS...";
  try {
    const res = await apiFetch("/ingest-live?limit_per_feed=8", { method: "POST" });
    showToast(
      `Live RSS Sync complete: +${res.added_count} new facts added (${res.skipped_duplicates} existing, ${res.promoted_clusters} clusters promoted).`
    );
    await refreshAllData();
  } catch (err) {
    showToast(`Live RSS Sync error: ${err.message}`);
  } finally {
    buttonEl.disabled = false;
    buttonEl.textContent = orig;
  }
}

function setupEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("claim-input").value = chip.dataset.sample;
    });
  });

  document.getElementById("check-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("check-submit-btn");
    const text = document.getElementById("claim-input").value.trim();
    if (text.length < 3) return;

    btn.disabled = true;
    btn.textContent = "Checking...";
    try {
      const result = await apiFetch("/check-claim", {
        method: "POST",
        body: JSON.stringify({
          text,
          source_channel: "web",
          record_claim: document.getElementById("record-claim-chk").checked,
          use_live_search: document.getElementById("live-search-chk").checked,
        }),
      });
      renderVerdictResult(result);
      await refreshAllData();
    } catch (err) {
      showToast(`Check failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Multilingual Fact-Check";
    }
  });

  document.getElementById("add-fact-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const created = await apiFetch("/facts", {
        method: "POST",
        body: JSON.stringify({
          claim: document.getElementById("fact-claim").value.trim(),
          verdict: document.getElementById("fact-verdict").value,
          category: document.getElementById("fact-category").value.trim(),
          source_name: document.getElementById("fact-source").value.trim(),
          source_url: document.getElementById("fact-url").value.trim(),
          explanation: document.getElementById("fact-explanation").value.trim(),
        }),
      });
      showToast(`Added fact ${created.id} and updated FAISS vector index!`);
      e.target.reset();
      await refreshAllData();
    } catch (err) {
      showToast(`Failed to add fact: ${err.message}`);
    }
  });

  document.getElementById("filter-claim-verdict").addEventListener("change", renderClaimsTable);
  document.getElementById("filter-claim-lang").addEventListener("change", renderClaimsTable);
  document.getElementById("filter-fact-search").addEventListener("input", renderFactsTable);
  document.getElementById("filter-fact-verdict").addEventListener("change", renderFactsTable);
  document.getElementById("close-cluster-btn").addEventListener("click", () => {
    activeClusterId = null;
    document.getElementById("cluster-detail-card").classList.add("hidden");
  });

  document
    .getElementById("sync-live-btn")
    .addEventListener("click", (e) => triggerLiveIngest(e.currentTarget));
  document
    .getElementById("kb-sync-btn")
    .addEventListener("click", (e) => triggerLiveIngest(e.currentTarget));
}

setupEvents();
refreshAllData();
