// ── utilities ──────────────────────────────────────────────────────────────

const $ = (s) => document.querySelector(s);

function esc(v) {
  return String(v ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function uniqueSorted(arr) {
  return [...new Set(arr.filter(Boolean))].sort((a, b) => a.localeCompare(b));
}

function relTime(epoch) {
  if (!epoch) return "never";
  const d = Math.max(0, Date.now() / 1000 - epoch);
  if (d < 5) return "just now";
  if (d < 60) return `${Math.round(d)}s ago`;
  if (d < 3600) return `${Math.round(d / 60)}m ago`;
  return `${Math.round(d / 3600)}h ago`;
}

async function api(path, options = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const payload = await r.json();
  if (!r.ok) throw new Error(payload.error || `HTTP ${r.status}`);
  return payload;
}

function setBusy(btn, busy) { if (btn) btn.disabled = busy; }

function renderError(el, err) {
  el.classList.remove("empty");
  el.innerHTML = `<span class="error">${esc(err.message || String(err))}</span>`;
}

// ── state ──────────────────────────────────────────────────────────────────

let _entities = [];
let _facts = [];
let _relations = [];

// ── element refs ───────────────────────────────────────────────────────────

const el = {
  statusStrip:  $("#statusStrip"),
  metricsGrid:  $("#metricsGrid"),
  entityList:   $("#entityList"),
  factList:     $("#factList"),
  entityFilter: $("#entityFilter"),
  typeFilter:   $("#typeFilter"),
  factFilter:   $("#factFilter"),
  relFilter:    $("#relFilter"),

  queryForm:    $("#queryForm"),
  queryText:    $("#queryText"),
  queryResult:  $("#queryResult"),
  forceAll:     $("#forceAll"),

  entityForm:      $("#entityForm"),
  entityCanonical: $("#entityCanonical"),
  entityType:      $("#entityType"),
  entityAliases:   $("#entityAliases"),

  factForm:           $("#factForm"),
  factSubjectEid:     $("#factSubjectEid"),
  factRelation:       $("#factRelation"),
  factObject:         $("#factObject"),
  factObjectIsEntity: $("#factObjectIsEntity"),
  ingestResult:       $("#ingestResult"),
  relationList:       $("#relationList"),

  settingsForm:         $("#settingsForm"),
  settingBeam:          $("#settingBeam"),
  settingMaxDepth:      $("#settingMaxDepth"),
  probeThreshold:       $("#probeThreshold"),
  probeThresholdValue:  $("#probeThresholdValue"),
  abstainThreshold:     $("#abstainThreshold"),
  abstainThresholdValue:$("#abstainThresholdValue"),

  probeForm:      $("#probeForm"),
  probeSubjectEid:$("#probeSubjectEid"),
  probeRelation:  $("#probeRelation"),
  probeResult:    $("#probeResult"),

  refreshButton: $("#refreshButton"),
};

// ── status / metrics ────────────────────────────────────────────────────────

function renderStatus(s) {
  const pills = [
    ["entities", s.n_entities],
    ["facts",    s.n_facts],
    ["relations", s.n_relations],
    ["dim",      s.embedding_dim],
    ["θ",        Number(s.settings?.probe_threshold ?? 0.15).toFixed(2)],
    ["gemini",   s.google_api_key ? "yes" : "no"],
    ["updated",  relTime(s.last_updated)],
  ];
  el.statusStrip.innerHTML = pills
    .map(([l, v]) => `<span class="status-pill">${esc(l)}: ${esc(v)}</span>`)
    .join("");

  el.metricsGrid.innerHTML = [
    ["Entities", s.n_entities],
    ["Facts",    s.n_facts],
    ["Relations", s.n_relations],
    ["Dim",      s.embedding_dim],
  ].map(([l, v]) =>
    `<div class="metric"><strong>${esc(v)}</strong><span>${esc(l)}</span></div>`
  ).join("");

  if (s.settings) applySettingsToForm(s.settings);
}

function applySettingsToForm(settings) {
  if (settings.beam       !== undefined) el.settingBeam.value     = settings.beam;
  if (settings.max_depth  !== undefined) el.settingMaxDepth.value = settings.max_depth;
  if (settings.probe_threshold !== undefined) {
    el.probeThreshold.value           = settings.probe_threshold;
    el.probeThresholdValue.textContent = Number(settings.probe_threshold).toFixed(2);
  }
  if (settings.abstain_threshold !== undefined) {
    el.abstainThreshold.value            = settings.abstain_threshold;
    el.abstainThresholdValue.textContent = Number(settings.abstain_threshold).toFixed(2);
  }
}

// ── memory: entities ────────────────────────────────────────────────────────

function renderEntities(entities) {
  _entities = entities;
  const currentType = el.typeFilter.value;
  const types = uniqueSorted(entities.map((e) => e.type).filter(Boolean));
  el.typeFilter.innerHTML = `<option value="">All types</option>` +
    types.map((t) => `<option value="${esc(t)}">${esc(t)}</option>`).join("");
  if (types.includes(currentType)) el.typeFilter.value = currentType;

  // Populate entity selects
  const opts = entities.map((e) =>
    `<option value="${esc(e.eid)}">${esc(e.label)} (${esc(e.eid)})</option>`
  ).join("");
  [el.factSubjectEid, el.probeSubjectEid].forEach((sel) => {
    const cur = sel.value;
    sel.innerHTML = `<option value="">— pick entity —</option>` + opts;
    if (entities.some((e) => e.eid === cur)) sel.value = cur;
  });

  applyEntityFilters();
}

function applyEntityFilters() {
  const q     = el.entityFilter.value.trim().toLowerCase();
  const type  = el.typeFilter.value;
  const filt  = _entities.filter((e) => {
    if (type && e.type !== type) return false;
    if (!q) return true;
    return [e.label, e.eid, e.type, ...(e.aliases || [])]
      .some((s) => String(s || "").toLowerCase().includes(q));
  });
  if (!_entities.length) {
    el.entityList.innerHTML = `<div class="result-block empty">No entities registered</div>`;
    return;
  }
  if (!filt.length) {
    el.entityList.innerHTML = `<div class="result-block empty">No entities match filter</div>`;
    return;
  }
  el.entityList.innerHTML = filt.map((e) => {
    const typeHtml = e.type
      ? `<span class="type-badge">${esc(e.type)}</span>` : "";
    const aliases  = (e.aliases || [])
      .filter((a) => a !== e.label.toLowerCase() && a !== e.label)
      .slice(0, 4)
      .map((a) => `<span class="alias-badge">${esc(a)}</span>`)
      .join("");
    return `
      <article class="entity-card">
        <div class="ec-name">${esc(e.label)}</div>
        <div class="ec-eid">${esc(e.eid)}</div>
        <div class="ec-meta">${typeHtml}${aliases}</div>
      </article>`;
  }).join("");
}

// ── memory: facts ───────────────────────────────────────────────────────────

function renderFacts(facts) {
  _facts = facts;
  const curRel = el.relFilter.value;
  _relations = uniqueSorted(facts.map((f) => f.relation));
  el.relFilter.innerHTML = `<option value="">All relations</option>` +
    _relations.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`).join("");
  if (_relations.includes(curRel)) el.relFilter.value = curRel;

  // Populate datalist for relation inputs
  el.relationList.innerHTML = _relations
    .map((r) => `<option value="${esc(r)}">`).join("");

  applyFactFilters();
}

function applyFactFilters() {
  const q   = el.factFilter.value.trim().toLowerCase();
  const rel = el.relFilter.value;
  const filt = _facts.filter((f) => {
    if (rel && f.relation !== rel) return false;
    if (!q) return true;
    return [f.subject_label, f.relation, f.object_label, f.subject_eid, f.object_eid]
      .some((s) => String(s || "").toLowerCase().includes(q));
  });
  if (!_facts.length) {
    el.factList.innerHTML = `<div class="result-block empty">No facts stored</div>`;
    return;
  }
  if (!filt.length) {
    el.factList.innerHTML = `<div class="result-block empty">No facts match filter</div>`;
    return;
  }
  el.factList.innerHTML = filt.slice().reverse().map((f) => {
    const objBadge = f.object_is_entity
      ? `<span class="entity-badge">entity</span>`
      : `<span class="literal-badge">literal</span>`;
    return `
      <article class="fact-card">
        <div class="fc-spo">${esc(f.subject_label)} → ${esc(f.object_label)}</div>
        <div class="fc-rel">${esc(f.relation)}</div>
        <div class="fc-meta">${objBadge}</div>
      </article>`;
  }).join("");
}

// ── data refresh ────────────────────────────────────────────────────────────

async function refresh() {
  const [status, entitiesPayload, factsPayload] = await Promise.all([
    api("/api/status"),
    api("/api/entities"),
    api("/api/facts"),
  ]);
  renderStatus(status);
  renderEntities(entitiesPayload.entities || []);
  renderFacts(factsPayload.facts || []);
}

// ── query rendering ─────────────────────────────────────────────────────────

function scoreBar(score, cls = "") {
  const pct = clamp(score, 0, 1).toFixed(3);
  return `<div class="conf-bar"><div class="fill ${esc(cls)}" style="transform: scaleX(${pct})"></div></div>`;
}

function renderAnswerBlock(type, answer) {
  if (type === "Answer") {
    const isNull = answer.value === null || answer.value === undefined;
    if (isNull) {
      return `
        <span class="answer-type-badge type-empty">Empty</span>
        <div class="answer-value abstain">${esc(answer.reason || "not found")}</div>`;
    }
    return `
      <span class="answer-type-badge type-answer">Answer</span>
      <div class="answer-value">${esc(answer.value)}</div>
      <div class="conf-bar-row">
        ${scoreBar(answer.confidence, "direct")}
        <span class="conf-score">${Number(answer.confidence).toFixed(3)}</span>
      </div>`;
  }

  if (type === "AnswerSet") {
    const items = (answer.answers || []).map((a, i) =>
      `<div class="answerset-item">
        <span>${esc(a.value)}</span>
        <span class="conf-score">${Number(a.confidence).toFixed(3)}</span>
      </div>`
    ).join("");
    return `
      <span class="answer-type-badge type-answerset">Answer Set · ${(answer.answers || []).length}</span>
      <div class="answerset-list">${items}</div>`;
  }

  if (type === "ClarificationRequest") {
    const opts = (answer.options || []).map((o) =>
      `<div class="clarification-option">${esc(o.value)} <span class="conf-score">${Number(o.confidence).toFixed(3)}</span></div>`
    ).join("");
    return `
      <span class="answer-type-badge type-clarification">Clarification</span>
      <p class="clarification-question">${esc(answer.question || "")}</p>
      ${opts}`;
  }

  return `<span class="answer-type-badge type-empty">Unknown</span>`;
}

function renderLatencyPills(lat = {}) {
  const entries = [
    ["intent",   lat.intent_ms,   "l-intent"],
    ["disambig", lat.disambig_ms, "l-disambig"],
    ["walk",     lat.walk_ms,     "l-walk"],
    ["total",    lat.total_ms,    "l-total"],
  ].filter(([, v]) => v !== undefined && v !== null);
  if (!entries.length) return "";
  return `<div class="latency-row">${entries
    .map(([l, v, c]) => `<span class="latency-pill ${c}">${esc(l)} <em>${Number(v).toFixed(1)}ms</em></span>`)
    .join("")}</div>`;
}

// ── trace rendering ─────────────────────────────────────────────────────────

function renderIntentStage(intent) {
  const rels = (intent.relation_phrases || []).join(", ") || "(none)";
  const timePart = intent.time_phrase
    ? `<div class="intent-chip ic-time"><span class="chip-label">time</span><span class="chip-value">${esc(intent.time_phrase)}</span></div>` : "";
  return `
    <div class="trace-stage">
      <span class="stage-num stage-1">1</span>
      <span class="stage-label">Intent Parse</span>
      <span class="stage-sub">${esc(intent.cardinality || "one")}</span>
    </div>
    <div class="intent-row">
      <div class="intent-chip ic-subject">
        <span class="chip-label">subject</span>
        <span class="chip-value">${esc(intent.subject_phrase || "(none)")}</span>
      </div>
      <div class="intent-chip ic-relations">
        <span class="chip-label">relations</span>
        <span class="chip-value">${esc(rels)}</span>
      </div>
      <div class="intent-chip ic-card">
        <span class="chip-label">cardinality</span>
        <span class="chip-value">${esc(intent.cardinality || "one")}</span>
      </div>
      ${timePart}
    </div>`;
}

function renderDisambigStage(disambig) {
  const ambigNote = disambig.ambiguous
    ? `<span class="disambig-ambig">ambiguous</span>` : "";
  const rows = (disambig.candidates || []).map((c, i) => {
    const cls = i === 0 ? "disambig-row top" : "disambig-row";
    const bullet = i === 0 ? "●" : "○";
    return `
      <div class="${cls}">
        <span class="disambig-eid">${esc(c.eid)}</span>
        <span>${esc(bullet)} ${esc(c.label)}</span>
        <span class="disambig-type">${esc(c.type || "—")}</span>
        <span class="conf-score">${Number(c.score).toFixed(3)}</span>
      </div>`;
  }).join("");
  const empty = !disambig.candidates?.length
    ? `<div class="meta-line" style="color:var(--red)">No candidates found for "${esc(disambig.surface)}"</div>` : "";
  return `
    <div class="trace-stage">
      <span class="stage-num stage-2">2</span>
      <span class="stage-label">Disambiguation</span>
      <span class="stage-sub">"${esc(disambig.surface)}" ${ambigNote}</span>
    </div>
    ${empty}${rows}`;
}

function renderWalkStage(chains) {
  if (!chains?.length) {
    return `
      <div class="trace-stage">
        <span class="stage-num stage-3">3</span>
        <span class="stage-label">Tree Walk</span>
        <span class="stage-sub">no branches</span>
      </div>
      <div class="meta-line" style="color:var(--muted)">No chains explored.</div>`;
  }

  const branchHtml = chains.map((chain) => {
    const brClass = chain.selected ? "walk-branch selected" : "walk-branch rejected";
    const steps = (chain.path || []).map((step, i) => {
      const hitCls = step.hit_type === "direct" ? "direct" : "algebraic";
      const hitSymbol = step.hit_type === "direct"
        ? `<span class="hit-direct">✓ direct</span>`
        : `<span class="hit-algebraic">~ algebraic</span>`;
      const arrow = i > 0 ? "" : "";
      return `
        <div class="walk-step">
          ${i > 0 ? `<span class="walk-arrow">→</span>` : ""}
          <div class="walk-chip ${hitCls}">
            <div class="walk-chip-subj">${esc(step.subject_label || step.subject)}</div>
            <div class="walk-chip-rel">${esc(step.relation)}</div>
            <div class="walk-chip-score">${hitSymbol} <span class="conf-score">${Number(step.score).toFixed(3)}</span></div>
          </div>
        </div>`;
    }).join("");

    const termCls = chain.selected ? "walk-terminal" : "walk-terminal rejected";
    const termLabel = chain.terminal_label || chain.terminal || "?";
    const minScore = Number(chain.min_score).toFixed(3);
    return `
      <div class="${brClass}">
        ${steps}
        ${chain.path?.length ? `<span class="walk-arrow">→</span>` : ""}
        <span class="${termCls}">${esc(termLabel)} · ${minScore}</span>
      </div>`;
  }).join("");

  return `
    <div class="trace-stage">
      <span class="stage-num stage-3">3</span>
      <span class="stage-label">Tree Walk</span>
      <span class="stage-sub">${chains.length} branch(es) · <span style="color:var(--green)">${chains.filter((c) => c.selected).length} selected</span></span>
    </div>
    <div class="walk-branches">${branchHtml}</div>`;
}

function renderCollapseStage(collapse) {
  const terminals = collapse?.terminals || [];
  const reason = collapse?.reason;
  const rows = terminals.map((t, i) => {
    const cls = i === 0 ? "collapse-row winner" : "collapse-row";
    return `
      <div class="${cls}">
        <span class="collapse-label">${esc(t.value)}</span>
        ${scoreBar(t.score, i === 0 ? "direct" : "")}
        <span class="conf-score">${Number(t.score).toFixed(3)}</span>
      </div>`;
  }).join("");
  const emptyNote = !terminals.length
    ? `<div class="meta-line" style="color:var(--red)">${esc(reason || "no terminals")}</div>` : "";
  return `
    <div class="trace-stage">
      <span class="stage-num stage-4">4</span>
      <span class="stage-label">Collapse</span>
      <span class="stage-sub">${terminals.length} terminal(s)</span>
    </div>
    ${emptyNote}
    <div class="collapse-grid">${rows}</div>`;
}

function renderTrace(trace) {
  if (!trace) return "";
  const intent   = renderIntentStage(trace.intent || {});
  const disambig = renderDisambigStage(trace.disambiguation || {});
  const walk     = renderWalkStage(trace.chains || []);
  const collapse = renderCollapseStage(trace.collapse || {});
  const nChains  = (trace.chains || []).length;
  const nSel     = (trace.chains || []).filter((c) => c.selected).length;
  return `
    <details class="trace" open>
      <summary>Memory Path · ${nChains} branch(es) · ${nSel} selected</summary>
      <div class="trace-body">
        ${intent}
        ${disambig}
        ${walk}
        ${collapse}
      </div>
    </details>`;
}

function renderQueryResult(payload) {
  el.queryResult.classList.remove("empty");
  const answerHtml  = renderAnswerBlock(payload.type, payload.answer || {});
  const latencyHtml = renderLatencyPills(payload.latencies_ms || {});
  const traceHtml   = renderTrace(payload.trace);
  el.queryResult.innerHTML = answerHtml + latencyHtml + traceHtml;
}

// ── probe rendering ─────────────────────────────────────────────────────────

function renderProbeResult(payload) {
  el.probeResult.classList.remove("empty");
  const subj  = esc(payload.subject_label || payload.subject_eid || "?");
  const rel   = esc(payload.relation || "?");
  const path  = payload.used_exact_index
    ? `<strong>fact_index</strong> → exact hit` : `<strong>HRR unbind</strong> → algebraic probe`;
  const hits  = payload.results || [];
  if (!hits.length) {
    el.probeResult.innerHTML = `
      <div class="probe-path-header">${subj} · <span style="color:var(--blue)">${rel}</span> · ${path}</div>
      <div class="meta-line" style="color:var(--muted)">No results above threshold ${Number(payload.threshold).toFixed(2)}</div>`;
    return;
  }
  const maxScore = Math.max(...hits.map((h) => h.score), 1e-6);
  const rows = hits.map((h) => {
    const ratio = clamp(h.score / maxScore, 0, 1).toFixed(3);
    return `
      <div class="probe-hit">
        <span class="hit-label">${esc(h.label || h.eid)}</span>
        <div class="hit-bar"><div class="fill ${esc(h.hit_type)}" style="transform: scaleX(${ratio})"></div></div>
        <span class="hit-score">${Number(h.score).toFixed(3)}</span>
      </div>
      <div style="font-size:0.68rem; color:var(--muted); padding-left: 2px; margin-top: -4px; margin-bottom: 4px">
        <span class="hit-type-${esc(h.hit_type)}">${esc(h.hit_type)}</span>
      </div>`;
  }).join("");
  el.probeResult.innerHTML = `
    <div class="probe-path-header">${subj} · <span style="color:var(--blue)">${rel}</span> · ${path}</div>
    ${rows}`;
}

// ── tab system ──────────────────────────────────────────────────────────────

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const pane = tab.closest(".pane");
    (pane || document).querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    (pane || document).querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    const target = (pane || document).querySelector(`[data-panel="${tab.dataset.tab}"]`);
    if (target) target.classList.add("active");
  });
});

// ── form wiring ─────────────────────────────────────────────────────────────

el.queryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter;
  setBusy(btn, true);
  try {
    const forceAll = el.forceAll.checked;
    let question = el.queryText.value.trim();
    if (forceAll && !/\ball\b/i.test(question)) question = question + " List all.";
    const payload = await api("/api/query", {
      method: "POST",
      body: JSON.stringify({ question }),
    });
    renderQueryResult(payload);
  } catch (err) {
    renderError(el.queryResult, err);
  } finally {
    setBusy(btn, false);
  }
});

el.entityForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter;
  setBusy(btn, true);
  try {
    const payload = await api("/api/entities", {
      method: "POST",
      body: JSON.stringify({
        canonical: el.entityCanonical.value.trim(),
        type:      el.entityType.value.trim(),
        aliases:   el.entityAliases.value.trim(),
      }),
    });
    el.ingestResult.classList.remove("empty");
    el.ingestResult.innerHTML = `
      <div class="meta-line">
        Registered <strong>${esc(payload.label)}</strong>
        <span class="disambig-eid">${esc(payload.eid)}</span>
        · total ${payload.n_entities} entities
      </div>`;
    el.entityCanonical.value = "";
    el.entityType.value = "";
    el.entityAliases.value = "";
    await refresh();
  } catch (err) {
    renderError(el.ingestResult, err);
  } finally {
    setBusy(btn, false);
  }
});

el.factForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter;
  setBusy(btn, true);
  try {
    const payload = await api("/api/facts", {
      method: "POST",
      body: JSON.stringify({
        subject_eid:      el.factSubjectEid.value,
        relation:         el.factRelation.value.trim(),
        object:           el.factObject.value.trim(),
        object_is_entity: el.factObjectIsEntity.checked,
      }),
    });
    el.ingestResult.classList.remove("empty");
    const f = payload.fact || {};
    el.ingestResult.innerHTML = `
      <div class="meta-line">
        Added <span class="fact-chip-mini">
          <strong>${esc(f.subject_label)}</strong>
          <span class="predicate">${esc(f.relation)}</span>
          <strong>${esc(f.object)}</strong>
        </span>
        · total ${payload.n_facts} facts
      </div>`;
    el.factRelation.value = "";
    el.factObject.value = "";
    await refresh();
  } catch (err) {
    renderError(el.ingestResult, err);
  } finally {
    setBusy(btn, false);
  }
});

el.settingsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter;
  setBusy(btn, true);
  try {
    const payload = await api("/api/settings", {
      method: "POST",
      body: JSON.stringify({
        beam:              parseInt(el.settingBeam.value, 10)      || 4,
        max_depth:         parseInt(el.settingMaxDepth.value, 10)  || 4,
        probe_threshold:   parseFloat(el.probeThreshold.value),
        abstain_threshold: parseFloat(el.abstainThreshold.value),
      }),
    });
    applySettingsToForm(payload.settings);
    await refresh();
  } catch (err) {
    renderError(el.probeResult, err);
  } finally {
    setBusy(btn, false);
  }
});

el.probeForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter;
  setBusy(btn, true);
  try {
    const payload = await api("/api/probe", {
      method: "POST",
      body: JSON.stringify({
        subject_eid: el.probeSubjectEid.value,
        relation:    el.probeRelation.value.trim(),
        threshold:   parseFloat(el.probeThreshold.value),
      }),
    });
    renderProbeResult(payload);
  } catch (err) {
    renderError(el.probeResult, err);
  } finally {
    setBusy(btn, false);
  }
});

// ── ingest text / url ───────────────────────────────────────────────────────

function renderExtractionResult(payload, mode = "ingest") {
  el.ingestResult.classList.remove("empty");
  const triples = payload.triples || [];
  const header = mode === "preview"
    ? `<strong>${triples.length}</strong> proposed triple(s) · click Ingest to write`
    : `<strong>${payload.added_facts ?? 0}</strong> fact(s) · <strong>${payload.added_entities ?? 0}</strong> new entities · total ${payload.n_facts ?? "?"}`;

  const source = payload.source ? `<span class="meta-line" style="margin-bottom:4px">Source: ${esc(payload.source)}</span>` : "";

  const chips = triples.slice(0, 30).map((t) => {
    const newSubj = !t.subject_eid ? `<span class="tc-new">+entity</span>` : "";
    const newObj  = (!t.object_eid && !t.object_is_literal) ? `<span class="tc-new">+entity</span>` : "";
    const litTag  = t.object_is_literal ? `<span class="tc-literal">literal</span>` : "";
    return `<span class="triple-chip">
      <strong>${esc(t.subject_label || t.subject)}</strong>${newSubj}
      <span class="tc-rel">${esc(t.relation)}</span>
      <strong>${esc(t.object_label || t.object)}</strong>${newObj}${litTag}
    </span>`;
  }).join("");
  const more = triples.length > 30
    ? `<div class="meta-line" style="margin-top:6px">… ${triples.length - 30} more</div>` : "";

  el.ingestResult.innerHTML = `
    ${source}
    <div class="meta-line">${header}</div>
    ${chips ? `<div class="triple-preview-list">${chips}</div>` : ""}
    ${more}`;
}

// text form
const textForm = $("#textForm");
const textPreviewBtn = $("#textPreviewBtn");

if (textPreviewBtn) {
  textPreviewBtn.addEventListener("click", async () => {
    setBusy(textPreviewBtn, true);
    try {
      const payload = await api("/api/ingest/text/preview", {
        method: "POST",
        body: JSON.stringify({
          text:   $("#textContent").value,
          domain: $("#textDomain").value.trim() || "text",
        }),
      });
      renderExtractionResult(payload, "preview");
    } catch (err) {
      renderError(el.ingestResult, err);
    } finally {
      setBusy(textPreviewBtn, false);
    }
  });
}

if (textForm) {
  textForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = e.submitter;
    setBusy(btn, true);
    try {
      const payload = await api("/api/ingest/text", {
        method: "POST",
        body: JSON.stringify({
          text:   $("#textContent").value,
          domain: $("#textDomain").value.trim() || "text",
        }),
      });
      renderExtractionResult(payload, "ingest");
      await refresh();
    } catch (err) {
      renderError(el.ingestResult, err);
    } finally {
      setBusy(btn, false);
    }
  });
}

// url form
const urlForm = $("#urlForm");
const urlPreviewBtn = $("#urlPreviewBtn");

// Stream a URL ingest via SSE so the browser doesn't time out on long
// SLM extractions (Wikipedia articles can take 1-2 minutes).
async function streamUrlIngest(path, body, mode) {
  const resp = await fetch(path, {
    method:  "POST",
    headers: { "Content-Type": "application/json", "Accept": "text/event-stream" },
    body:    JSON.stringify(body),
  });
  if (!resp.ok || !resp.body) {
    throw new Error(`HTTP ${resp.status}`);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let lastResult = null;
  const renderProgress = (label) => {
    if (el.ingestResult) {
      el.ingestResult.innerHTML =
        `<div class="muted">${label}</div>`;
    }
  };
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n\n");
    buf = lines.pop() || "";
    for (const block of lines) {
      const line = block.trim();
      if (!line.startsWith("data:")) continue;
      let evt;
      try { evt = JSON.parse(line.slice(5).trim()); } catch { continue; }
      if (evt.type === "fetching") {
        renderProgress(`Fetching ${evt.url}…`);
      } else if (evt.type === "fetched") {
        renderProgress(`Fetched ${evt.text_chars} chars from ${evt.source}. Extracting…`);
      } else if (evt.type === "stage") {
        renderProgress(`Extraction pass ${evt.pass}…`);
      } else if (evt.type === "triples") {
        renderProgress(`Pass ${evt.pass}: ${evt.count} triples so far…`);
      } else if (evt.type === "result") {
        lastResult = evt;
      } else if (evt.type === "committed") {
        lastResult = { ...lastResult, ...evt };
      } else if (evt.type === "error") {
        throw new Error(evt.message);
      }
    }
  }
  if (lastResult) {
    renderExtractionResult(lastResult, mode);
  }
}

if (urlPreviewBtn) {
  urlPreviewBtn.addEventListener("click", async () => {
    setBusy(urlPreviewBtn, true);
    try {
      await streamUrlIngest("/api/ingest/url/preview/stream", {
        url:    $("#urlInput").value.trim(),
        domain: $("#urlDomain").value.trim() || "web",
      }, "preview");
    } catch (err) {
      renderError(el.ingestResult, err);
    } finally {
      setBusy(urlPreviewBtn, false);
    }
  });
}

if (urlForm) {
  urlForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = e.submitter;
    setBusy(btn, true);
    try {
      await streamUrlIngest("/api/ingest/url/stream", {
        url:    $("#urlInput").value.trim(),
        domain: $("#urlDomain").value.trim() || "web",
      }, "ingest");
      await refresh();
    } catch (err) {
      renderError(el.ingestResult, err);
    } finally {
      setBusy(btn, false);
    }
  });
}

// ── slider live labels ───────────────────────────────────────────────────────

el.probeThreshold.addEventListener("input", () => {
  el.probeThresholdValue.textContent = Number(el.probeThreshold.value).toFixed(2);
});
el.abstainThreshold.addEventListener("input", () => {
  el.abstainThresholdValue.textContent = Number(el.abstainThreshold.value).toFixed(2);
});

// ── filter listeners ─────────────────────────────────────────────────────────

el.entityFilter.addEventListener("input",  applyEntityFilters);
el.typeFilter.addEventListener("change",   applyEntityFilters);
el.factFilter.addEventListener("input",    applyFactFilters);
el.relFilter.addEventListener("change",    applyFactFilters);
el.refreshButton.addEventListener("click", () =>
  refresh().catch((err) => renderError(el.queryResult, err)));

// ── boot ─────────────────────────────────────────────────────────────────────

refresh().catch((err) => renderError(el.queryResult, err));
