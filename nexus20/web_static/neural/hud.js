class Hud {
  constructor(graph, layout, renderer, animator, mutations) {
    this.graph = graph;
    this.layout = layout;
    this.renderer = renderer;
    this.animator = animator;
    this.mutations = mutations;

    this.searchPanelOpen = false;
    this.detailPanelOpen = false;
    this.currentNeighborhood = null;
    this.searchFilter = 'all';
    this._searchDebounce = null;
    this._queryRunning = false;
    this._ingestRunning = false;
    this._ingestStartTime = null;
    this._ingestTimerInterval = null;
    this._devPanelOpen = false;
    this._streamedChunks = [];

    this._bindElements();
    this._bindEvents();
  }

  _bindElements() {
    this.el = {
      hudStats: document.getElementById('hudStats'),
      queryInput: document.getElementById('queryInput'),
      queryBtn: document.getElementById('queryBtn'),
      autoFlyToggle: document.getElementById('autoFlyToggle'),
      searchPanel: document.getElementById('searchPanel'),
      searchPanelClose: document.getElementById('searchPanelClose'),
      searchInput: document.getElementById('searchInput'),
      searchFilters: document.getElementById('searchFilters'),
      searchResults: document.getElementById('searchResults'),
      detailPanel: document.getElementById('detailPanel'),
      detailPanelClose: document.getElementById('detailPanelClose'),
      detailTitle: document.getElementById('detailTitle'),
      detailBody: document.getElementById('detailBody'),
      minimapCanvas: document.getElementById('minimapCanvas'),
      animModeBar: document.getElementById('animModeBar'),
      ingestBar: document.getElementById('ingestBar'),
      ingestInput: document.getElementById('ingestInput'),
      ingestPreviewBtn: document.getElementById('ingestPreviewBtn'),
      ingestBtn: document.getElementById('ingestBtn'),
      ingestPreview: document.getElementById('ingestPreview'),
      ingestPreviewClose: document.getElementById('ingestPreviewClose'),
      ingestPreviewTitle: document.getElementById('ingestPreviewTitle'),
      ingestPreviewBody: document.getElementById('ingestPreviewBody'),
      ingestDomain: document.getElementById('ingestDomain'),
      ingestCommitBtn: document.getElementById('ingestCommitBtn'),
      ingestProgress: document.getElementById('ingestProgress'),
      ingestProgressLabel: document.getElementById('ingestProgressLabel'),
      ingestProgressTimer: document.getElementById('ingestProgressTimer'),
      devPanel: document.getElementById('devPanel'),
      devPanelToggle: document.getElementById('devPanelToggle'),
      devPanelClose: document.getElementById('devPanelClose'),
      devPanelBody: document.getElementById('devPanelBody'),
      contextMenu: document.getElementById('contextMenu'),
      modalOverlay: document.getElementById('modalOverlay'),
      modalTitle: document.getElementById('modalTitle'),
      modalBody: document.getElementById('modalBody'),
      modalClose: document.getElementById('modalClose'),
      modalCancel: document.getElementById('modalCancel'),
      modalSave: document.getElementById('modalSave'),
      queryResultCard: document.getElementById('queryResultCard'),
      qrcType: document.getElementById('qrcType'),
      qrcBody: document.getElementById('qrcBody'),
      qrcClose: document.getElementById('qrcClose'),
      toastContainer: document.getElementById('toastContainer'),
      addEntityBtn: document.getElementById('addEntityBtn'),
      addFactBtn: document.getElementById('addFactBtn'),
    };
  }

  _bindEvents() {
    this.el.searchPanelClose.addEventListener('click', () => this.closeSearchPanel());
    this.el.detailPanelClose.addEventListener('click', () => this.closeDetailPanel());

    this.el.searchInput.addEventListener('input', () => {
      clearTimeout(this._searchDebounce);
      this._searchDebounce = setTimeout(() => this._doSearch(), 150);
    });

    this.el.searchFilters.querySelectorAll('.search-filter').forEach(btn => {
      btn.addEventListener('click', () => {
        this.el.searchFilters.querySelectorAll('.search-filter').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.searchFilter = btn.dataset.filter;
        this._doSearch();
      });
    });

    this.el.animModeBar.querySelectorAll('.anim-mode-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        this.el.animModeBar.querySelectorAll('.anim-mode-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.animator.setMode(btn.dataset.mode);
      });
    });

    this.el.queryBtn.addEventListener('click', () => this._runQuery());
    this.el.queryInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') this._runQuery();
    });
    this.el.qrcClose.addEventListener('click', () => {
      this.el.queryResultCard.style.display = 'none';
    });

    this.el.ingestPreviewBtn.addEventListener('click', () => this._previewIngest());
    this.el.ingestBtn.addEventListener('click', () => this._previewIngest());
    this.el.ingestInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') this._previewIngest();
    });
    this.el.ingestPreviewClose.addEventListener('click', () => {
      this.el.ingestPreview.style.display = 'none';
    });
    this.el.ingestCommitBtn.addEventListener('click', () => this._commitIngest());

    this.el.addEntityBtn.addEventListener('click', () => this._showAddEntityModal());
    this.el.addFactBtn.addEventListener('click', () => this._showAddFactModal());

    this.el.devPanelToggle.addEventListener('click', () => this._toggleDevPanel());
    this.el.devPanelClose.addEventListener('click', () => this._toggleDevPanel(false));
    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey && e.shiftKey && e.key === 'D') {
        e.preventDefault();
        this._toggleDevPanel();
      }
    });

    this.el.modalClose.addEventListener('click', () => this._closeModal());
    this.el.modalCancel.addEventListener('click', () => this._closeModal());

    document.addEventListener('click', (e) => {
      if (!this.el.contextMenu.contains(e.target)) {
        this.hideContextMenu();
      }
    });

    this.el.contextMenu.querySelectorAll('.ctx-item').forEach(item => {
      item.addEventListener('click', () => this._handleContextAction(item.dataset.action));
    });
  }

  updateStats() {
    const nEntities = this.graph.entities.size;
    const nFacts = this.graph.facts.length;
    const nRelations = this.graph.relations.length;
    const zoom = this.renderer.viewport.zoom.toFixed(2);
    this.el.hudStats.innerHTML = [
      `<span class="stat-pill">${nEntities} entities</span>`,
      `<span class="stat-pill">${nFacts} facts</span>`,
      `<span class="stat-pill">${nRelations} rels</span>`,
      `<span class="stat-pill">${zoom}x</span>`,
    ].join('');
  }

  openSearchPanel() {
    this.searchPanelOpen = true;
    this.el.searchPanel.classList.add('open');
    this.el.searchInput.focus();
  }

  closeSearchPanel() {
    this.searchPanelOpen = false;
    this.el.searchPanel.classList.remove('open');
  }

  toggleSearchPanel() {
    if (this.searchPanelOpen) this.closeSearchPanel();
    else this.openSearchPanel();
  }

  async _doSearch() {
    const query = this.el.searchInput.value.trim();
    if (!query) {
      this.el.searchResults.innerHTML = '<div class="search-empty">Type to search memories</div>';
      return;
    }

    const results = this.graph.localSearch(query);

    let html = '';

    if (this.searchFilter === 'all' || this.searchFilter === 'entities') {
      if (results.entities.length) {
        html += `<div class="search-section-title">Entities (${results.entities.length})</div>`;
        for (const e of results.entities) {
          const color = this.renderer.getEntityColor(e.type);
          html += `<div class="search-entity-item" data-eid="${esc(e.eid)}">
            <span class="se-icon" style="background:${color}"></span>
            <span class="se-label">${esc(e.label)}</span>
            <span class="se-type">${esc(e.type)}</span>
          </div>`;
        }
      }
    }

    if (this.searchFilter === 'all' || this.searchFilter === 'facts') {
      if (results.facts.length) {
        html += `<div class="search-section-title">Facts (${results.facts.length})</div>`;
        for (const f of results.facts) {
          html += `<div class="search-fact-item" data-subject-eid="${esc(f.subject_eid)}" data-object-eid="${esc(f.object_eid)}" data-relation="${esc(f.relation)}">
            <span class="sf-spo">
              <span class="sf-subj">${esc(f.subject_label)}</span>
              <span class="sf-arrow">→</span>
              <span class="sf-rel">${esc(f.relation)}</span>
              <span class="sf-arrow">→</span>
              <span>${esc(f.object_label)}</span>
            </span>
          </div>`;
        }
      }
    }

    if (!html) {
      html = '<div class="search-empty">No results found</div>';
    }

    this.el.searchResults.innerHTML = html;

    this.el.searchResults.querySelectorAll('.search-entity-item').forEach(item => {
      item.addEventListener('click', () => {
        const eid = item.dataset.eid;
        this._selectAndFlyTo(eid);
        this.closeSearchPanel();
      });
    });

    this.el.searchResults.querySelectorAll('.search-fact-item').forEach(item => {
      item.addEventListener('click', () => {
        const eid = item.dataset.subjectEid;
        this._selectAndFlyTo(eid);
        this.closeSearchPanel();
      });
    });
  }

  async _selectAndFlyTo(eid) {
    this.renderer.selectedEid = eid;
    const autoFly = this.el.autoFlyToggle.checked;
    if (autoFly) {
      await this.animator.flyTo(eid, this.layout);
    }
    await this.openDetailPanel(eid);
  }

  async openDetailPanel(eid) {
    this.detailPanelOpen = true;
    this.el.detailPanel.classList.add('open');

    this.el.detailBody.innerHTML = '<div class="detail-empty">Loading...</div>';

    const neighborhood = await this.graph.fetchNeighborhood(eid);
    this.currentNeighborhood = neighborhood;

    const entity = neighborhood.entity;
    const color = this.renderer.getEntityColor(entity.type);

    let html = `
      <div class="detail-entity-name" style="color:${color}">${esc(entity.label)}</div>
      <div class="detail-entity-eid">${esc(entity.eid)}</div>
      ${entity.type ? `<div class="detail-type-badge" style="border-color:${color};color:${color}">${esc(entity.type)}</div>` : ''}
      <div class="detail-section">
        <div class="detail-section-title">Aliases</div>
        <div class="detail-aliases">
          ${(entity.aliases || []).map(a => `<span class="detail-alias">${esc(a)}</span>`).join('')}
        </div>
      </div>
    `;

    if (neighborhood.outgoing_facts.length) {
      html += `<div class="detail-section">
        <div class="detail-section-title">Outgoing (${neighborhood.outgoing_facts.length})</div>`;
      for (const f of neighborhood.outgoing_facts) {
        const objBadge = f.object_is_entity ? `<span class="df-entity-badge">E</span>` : '';
        html += `<div class="detail-fact-item" data-action="edit-fact"
          data-subject-eid="${esc(f.subject_eid)}" data-relation="${esc(f.relation)}" data-object-eid="${esc(f.object_eid)}">
          <span class="df-obj">${esc(f.subject_label)}</span>
          <span class="df-arrow">→</span>
          <span class="df-rel">${esc(f.relation)}</span>
          <span class="df-arrow">→</span>
          <span class="df-obj">${esc(f.object_label)}</span>
          ${objBadge}
        </div>`;
      }
      html += '</div>';
    }

    if (neighborhood.incoming_facts.length) {
      html += `<div class="detail-section">
        <div class="detail-section-title">Incoming (${neighborhood.incoming_facts.length})</div>`;
      for (const f of neighborhood.incoming_facts) {
        html += `<div class="detail-fact-item" data-action="edit-fact"
          data-subject-eid="${esc(f.subject_eid)}" data-relation="${esc(f.relation)}" data-object-eid="${esc(f.object_eid)}">
          <span class="df-obj">${esc(f.subject_label)}</span>
          <span class="df-arrow">→</span>
          <span class="df-rel">${esc(f.relation)}</span>
          <span class="df-arrow">→</span>
          <span class="df-obj">${esc(f.object_label)}</span>
        </div>`;
      }
      html += '</div>';
    }

    html += `<div class="detail-btn-row">
      <button class="detail-btn" data-action="edit-entity">Edit</button>
      <button class="detail-btn" data-action="delete-entity" style="color:var(--neon-red);border-color:var(--neon-red)">Delete</button>
    </div>`;

    this.el.detailBody.innerHTML = html;

    this.el.detailBody.querySelectorAll('[data-action="edit-entity"]').forEach(btn => {
      btn.addEventListener('click', () => this._showEditEntityModal(neighborhood));
    });

    this.el.detailBody.querySelectorAll('[data-action="delete-entity"]').forEach(btn => {
      btn.addEventListener('click', () => this._confirmDeleteEntity(eid, entity.label));
    });

    this.el.detailBody.querySelectorAll('[data-action="edit-fact"]').forEach(item => {
      item.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        this._showEditFactModal({
          subject_eid: item.dataset.subjectEid,
          relation: item.dataset.relation,
          object_eid: item.dataset.objectEid,
        });
      });
    });
  }

  closeDetailPanel() {
    this.detailPanelOpen = false;
    this.el.detailPanel.classList.remove('open');
    this.currentNeighborhood = null;
  }

  showContextMenu(x, y, type) {
    this._contextTarget = type;
    const menu = this.el.contextMenu;
    menu.querySelectorAll('.ctx-item').forEach(item => {
      const action = item.dataset.action;
      if (type.type === 'edge') {
        item.style.display = (action === 'edit' || action === 'delete') ? '' : 'none';
      } else {
        item.style.display = '';
      }
    });
    menu.style.display = 'block';
    menu.style.left = x + 'px';
    menu.style.top = y + 'px';

    const rect = menu.getBoundingClientRect();
    if (rect.right > window.innerWidth) menu.style.left = (x - rect.width) + 'px';
    if (rect.bottom > window.innerHeight) menu.style.top = (y - rect.height) + 'px';
  }

  hideContextMenu() {
    this.el.contextMenu.style.display = 'none';
  }

  async _handleContextAction(action) {
    this.hideContextMenu();
    const target = this._contextTarget;
    if (!target) return;

    if (action === 'edit') {
      if (target.type === 'entity') {
        const n = await this.graph.fetchNeighborhood(target.eid);
        this._showEditEntityModal(n);
      } else if (target.type === 'edge') {
        this._showEditFactModal(target.fact);
      }
    } else if (action === 'delete') {
      if (target.type === 'entity') {
        const entity = this.graph.getEntity(target.eid);
        this._confirmDeleteEntity(target.eid, entity ? entity.label : target.eid);
      } else if (target.type === 'edge') {
        this._confirmDeleteFact(target.fact);
      }
    } else if (action === 'probe') {
      this.renderer.selectedEid = target.eid;
      await this.openDetailPanel(target.eid);
    } else if (action === 'add-fact') {
      this.renderer.selectedEid = target.eid;
      this._showAddFactModal(target.eid);
    }
  }

  async _runQuery() {
    const question = this.el.queryInput.value.trim();
    if (!question || this._queryRunning) return;

    this._queryRunning = true;
    this.el.queryBtn.disabled = true;

    try {
      const result = await this.graph.runQuery(question);

      this._renderQueryResult(result);

      if (this.el.autoFlyToggle.checked && result.trace) {
        const chains = result.trace.chains || [];
        const selectedChain = chains.find(c => c.selected);
        if (selectedChain && selectedChain.path && selectedChain.path.length > 0) {
          const pathEids = selectedChain.path.map(s => s.subject || s.subject_eid);
          if (selectedChain.terminal) pathEids.push(selectedChain.terminal);
          const validEids = pathEids.filter(eid => this.layout.getPosition(eid));
          if (validEids.length > 0) {
            this.renderer.setHighlightedPath(validEids);
            const edges = [];
            for (let i = 0; i < validEids.length - 1; i++) {
              edges.push({ subject_eid: validEids[i], object_eid: validEids[i + 1], color: '#00ff88' });
            }
            this.renderer.setHighlightedEdges(edges);
            await this.animator.flyToChain(validEids, this.layout);
          }
        } else if (result.answer && result.answer.value) {
          const candidates = [...this.graph.entities.values()]
            .filter(e => e.label.toLowerCase() === result.answer.value.toLowerCase());
          if (candidates.length > 0) {
            await this.animator.flyTo(candidates[0].eid, this.layout);
            this.renderer.selectedEid = candidates[0].eid;
            await this.openDetailPanel(candidates[0].eid);
          }
        }
      }
    } catch (err) {
      this.showToast(err.message, 'danger');
    } finally {
      this._queryRunning = false;
      this.el.queryBtn.disabled = false;
    }
  }

  _renderQueryResult(result) {
    const card = this.el.queryResultCard;
    const type = result.type || 'Empty';
    this.el.qrcType.textContent = type;
    this.el.qrcType.className = `qrc-type type-${type.toLowerCase().replace('set', 'set')}`;

    let html = '';
    if (type === 'Answer') {
      if (result.answer.value === null || result.answer.value === undefined) {
        html = `<div style="color:var(--muted);font-style:italic">${esc(result.answer.reason || 'not found')}</div>`;
      } else {
        html = `<div class="qrc-value">${esc(result.answer.value)}</div>`;
        html += `<div style="font-size:0.72rem;color:var(--muted)">confidence: ${Number(result.answer.confidence || 0).toFixed(3)}</div>`;
        if (result.answer.chain) {
          html += '<div style="margin-top:8px">';
          for (const step of result.answer.chain) {
            html += `<div class="qrc-chain-step">
              <span>${esc(step.subject_label || step.subject)}</span>
              <span class="qrc-arrow">→</span>
              <span class="qrc-rel">${esc(step.relation)}</span>
              <span class="qrc-arrow">→</span>
              <span>${esc(step.object_label || step.object)}</span>
            </div>`;
          }
          html += '</div>';
        }
      }
    } else if (type === 'AnswerSet') {
      const answers = result.answer.answers || [];
      for (const a of answers) {
        html += `<div style="padding:3px 0;font-weight:700">${esc(a.value)} <span style="color:var(--muted);font-size:0.72rem">${Number(a.confidence).toFixed(3)}</span></div>`;
      }
    } else if (type === 'ClarificationRequest') {
      html = `<div style="font-style:italic;color:var(--muted)">${esc(result.answer.question || '')}</div>`;
    }

    this.el.qrcBody.innerHTML = html;
    card.style.display = 'block';

    if (result.latencies_ms) {
      const lat = result.latencies_ms;
      html += `<div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap">
        <span class="stat-pill">${lat.intent_ms?.toFixed(1) || '?'}ms intent</span>
        <span class="stat-pill">${lat.disambig_ms?.toFixed(1) || '?'}ms disambig</span>
        <span class="stat-pill">${lat.walk_ms?.toFixed(1) || '?'}ms walk</span>
        <span class="stat-pill">${lat.total_ms?.toFixed(1) || '?'}ms total</span>
      </div>`;
    }
  }

  async _previewIngest() {
    const text = this.el.ingestInput.value.trim();
    if (!text || this._ingestRunning) return;

    this._ingestRunning = true;
    this._ingestStartTime = performance.now();
    this._streamedChunks = [];
    this._setIngestButtonsEnabled(false);

    this.el.ingestPreview.style.display = 'flex';
    this.el.ingestPreviewTitle.textContent = 'Extracting...';
    this.el.ingestPreviewBody.innerHTML = '';
    this.el.ingestProgress.style.display = 'flex';
    this.el.ingestProgressLabel.textContent = 'Pass 1/2 — extracting facts...';
    this._startIngestTimer();

    if (this._devPanelOpen) {
      this.el.devPanelBody.innerHTML = '';
    }

    const domain = this.el.ingestDomain.value.trim() || 'text';

    try {
      const result = await this.graph.ingestTextPreviewStream(text, domain, (evt) => {
        this._handleStreamEvent(evt);
      });

      if (result && result.triples) {
        this._ingestPreviewTriples = result.triples;
        this.el.ingestPreviewTitle.textContent = `Extracted ${this._ingestPreviewTriples.length} triple(s)`;
        this._renderPreviewTriples(this._ingestPreviewTriples);
      } else {
        this._ingestPreviewTriples = [];
        this.el.ingestPreviewTitle.textContent = 'No triples extracted';
        this.el.ingestPreviewBody.innerHTML = '<div style="color:var(--muted)">No triples extracted</div>';
      }
    } catch (err) {
      this.el.ingestPreviewTitle.textContent = 'Extraction failed';
      this.el.ingestPreviewBody.innerHTML = `<div style="color:var(--neon-red)">${esc(err.message)}</div>`;
      this.showToast(err.message, 'danger');
    } finally {
      this._stopIngestTimer();
      this.el.ingestProgress.style.display = 'none';
      this._setIngestButtonsEnabled(true);
      this._ingestRunning = false;
    }
  }

  _handleStreamEvent(evt) {
    if (evt.type === 'stage') {
      this.el.ingestProgressLabel.textContent = `Pass ${evt.pass}/2 — extracting facts...`;
      document.getElementById('ingestProgressFill').style.width = evt.pass === 1 ? '10%' : '50%';
      if (this._devPanelOpen) {
        this._appendDevLine(`\n--- PASS ${evt.pass} ---\n`, 'dev-stage');
      }
    } else if (evt.type === 'chunk') {
      this._streamedChunks.push(evt.text);
      const fill = document.getElementById('ingestProgressFill');
      if (fill) {
        const current = parseFloat(fill.style.width) || 0;
        fill.style.width = Math.min(current + 0.5, 90) + '%';
      }
      if (this._devPanelOpen) {
        this._appendDevText(evt.text);
      }
    } else if (evt.type === 'raw') {
      if (this._devPanelOpen) {
        this._appendDevLine(`\n[raw pass ${evt.pass}: ${evt.text.length} chars]\n`, 'dev-meta');
      }
    } else if (evt.type === 'triples') {
      this.el.ingestProgressLabel.textContent = `Pass ${evt.pass}/2 — found ${evt.count} triple(s)`;
      document.getElementById('ingestProgressFill').style.width = evt.pass === 1 ? '45%' : '90%';
      if (this._devPanelOpen) {
        this._appendDevLine(`\n✓ Pass ${evt.pass}: ${evt.count} triple(s)\n`, 'dev-success');
      }
    } else if (evt.type === 'result') {
      this._ingestPreviewTriples = evt.triples || [];
      document.getElementById('ingestProgressFill').style.width = '95%';
    } else if (evt.type === 'done') {
      this.el.ingestProgressLabel.textContent = `Done in ${evt.elapsed_s}s`;
      document.getElementById('ingestProgressFill').style.width = '100%';
      if (this._devPanelOpen) {
        this._appendDevLine(`\n--- DONE (${evt.elapsed_s}s) ---\n`, 'dev-meta');
      }
    } else if (evt.type === 'error') {
      if (this._devPanelOpen) {
        this._appendDevLine(`\n✗ ERROR: ${evt.message}\n`, 'dev-error');
      }
    }
  }

  _renderPreviewTriples(triples) {
    let html = '';
    for (let i = 0; i < triples.length; i++) {
      const t = triples[i];
      const newSubj = !t.subject_eid ? '<span class="tr-badge new-entity">+entity</span>' : '';
      const litBadge = t.object_is_literal ? '<span class="tr-badge literal">literal</span>' : '';
      const confBadge = t.confidence < 1.0
        ? `<span class="tr-badge confidence" style="border-color:var(--neon-amber);color:var(--neon-amber)">${(t.confidence * 100).toFixed(0)}%</span>`
        : '';
      html += `<div class="triple-row">
        <input type="checkbox" checked data-index="${i}" />
        <span class="tr-subj">${esc(t.subject_label || t.subject)}</span>${newSubj}
        <span class="tr-rel">${esc(t.relation)}</span>
        <span class="tr-obj">${esc(t.object_label || t.object)}</span>${litBadge}${confBadge}
      </div>`;
    }
    this.el.ingestPreviewBody.innerHTML = html || '<div style="color:var(--muted)">No triples extracted</div>';
  }

  _setIngestButtonsEnabled(enabled) {
    const opacity = enabled ? '1' : '0.5';
    const pointer = enabled ? 'auto' : 'none';
    this.el.ingestPreviewBtn.disabled = !enabled;
    this.el.ingestBtn.disabled = !enabled;
    this.el.ingestPreviewBtn.style.opacity = opacity;
    this.el.ingestBtn.style.opacity = opacity;
    this.el.ingestInput.style.pointerEvents = pointer;
  }

  _startIngestTimer() {
    this._stopIngestTimer();
    this._ingestTimerInterval = setInterval(() => {
      const elapsed = ((performance.now() - this._ingestStartTime) / 1000).toFixed(1);
      this.el.ingestProgressTimer.textContent = `${elapsed}s`;
    }, 100);
  }

  _stopIngestTimer() {
    if (this._ingestTimerInterval) {
      clearInterval(this._ingestTimerInterval);
      this._ingestTimerInterval = null;
    }
  }

  _toggleDevPanel(force) {
    this._devPanelOpen = force !== undefined ? force : !this._devPanelOpen;
    this.el.devPanel.classList.toggle('open', this._devPanelOpen);
    this.el.devPanelToggle.classList.toggle('active', this._devPanelOpen);
  }

  _appendDevLine(text, cls) {
    const span = document.createElement('span');
    span.className = cls || '';
    span.textContent = text;
    this.el.devPanelBody.appendChild(span);
    this.el.devPanelBody.scrollTop = this.el.devPanelBody.scrollHeight;
  }

  _appendDevText(text) {
    if (this.el.devPanelBody.lastChild &&
        this.el.devPanelBody.lastChild.className === 'dev-stream') {
      this.el.devPanelBody.lastChild.textContent += text;
    } else {
      const span = document.createElement('span');
      span.className = 'dev-stream';
      span.textContent = text;
      this.el.devPanelBody.appendChild(span);
    }
    this.el.devPanelBody.scrollTop = this.el.devPanelBody.scrollHeight;
  }

  async _commitIngest() {
    const text = this.el.ingestInput.value.trim();
    if (!text) return;

    const domain = this.el.ingestDomain.value.trim() || 'text';
    await this.mutations.ingestText(text, domain);
    this.el.ingestPreview.style.display = 'none';
    this.el.ingestInput.value = '';
    this.updateStats();
  }

  _showEditEntityModal(neighborhood) {
    const entity = neighborhood.entity;
    this.el.modalTitle.textContent = 'Edit Entity';
    this.el.modalBody.innerHTML = `
      <div class="modal-field">
        <label>Label</label>
        <input id="modalFieldLabel" value="${esc(entity.label)}" />
      </div>
      <div class="modal-field">
        <label>Type</label>
        <input id="modalFieldType" value="${esc(entity.type)}" />
      </div>
      <div class="modal-field">
        <label>Aliases (comma-separated)</label>
        <input id="modalFieldAliases" value="${esc((entity.aliases || []).join(', '))}" />
      </div>
    `;

    this.el.modalSave.onclick = async () => {
      const label = document.getElementById('modalFieldLabel').value.trim();
      const type = document.getElementById('modalFieldType').value.trim();
      const aliasesStr = document.getElementById('modalFieldAliases').value.trim();
      const aliases = aliasesStr ? aliasesStr.split(',').map(a => a.trim()).filter(Boolean) : [];
      await this.mutations.patchEntity(entity.eid, { canonical: label, type, aliases });
      this._closeModal();
      await this.openDetailPanel(entity.eid);
    };

    this.el.modalOverlay.style.display = 'flex';
  }

  _showEditFactModal(fact) {
    this.el.modalTitle.textContent = 'Edit Fact';
    const subjLabel = this.graph.getEntity(fact.subject_eid)?.label || fact.subject_eid;
    const objLabel = this.graph.getEntity(fact.object_eid)?.label || fact.object_eid;

    this.el.modalBody.innerHTML = `
      <div class="modal-field">
        <label>Subject</label>
        <input value="${esc(subjLabel)}" class="locked" readonly />
      </div>
      <div class="modal-field">
        <label>Relation</label>
        <input id="modalFieldRelation" value="${esc(fact.relation)}" />
      </div>
      <div class="modal-field">
        <label>Object</label>
        <input id="modalFieldObject" value="${esc(objLabel)}" />
      </div>
    `;

    this.el.modalSave.onclick = async () => {
      const newRelation = document.getElementById('modalFieldRelation').value.trim();
      const newObject = document.getElementById('modalFieldObject').value.trim();
      if (newRelation || newObject) {
        const updates = {};
        if (newRelation) updates.new_relation = newRelation;
        if (newObject) updates.new_object = newObject;
        await this.mutations.patchFact({
          subject_eid: fact.subject_eid,
          relation: fact.relation,
          object_eid: fact.object_eid,
          ...updates,
        });
        this._closeModal();
        this.updateStats();
      }
    };

    this.el.modalOverlay.style.display = 'flex';
  }

  _showAddEntityModal() {
    this.el.modalTitle.textContent = 'New Entity';
    this.el.modalBody.innerHTML = `
      <div class="modal-field">
        <label>Label</label>
        <input id="modalFieldLabel" placeholder="Entity name" />
      </div>
      <div class="modal-field">
        <label>Type</label>
        <input id="modalFieldType" placeholder="person, company, city..." />
      </div>
      <div class="modal-field">
        <label>Aliases (comma-separated)</label>
        <input id="modalFieldAliases" placeholder="alias1, alias2" />
      </div>
    `;

    this.el.modalSave.onclick = async () => {
      const label = document.getElementById('modalFieldLabel').value.trim();
      const type = document.getElementById('modalFieldType').value.trim();
      const aliasesStr = document.getElementById('modalFieldAliases').value.trim();
      const aliases = aliasesStr ? aliasesStr.split(',').map(a => a.trim()).filter(Boolean) : [];
      if (label) {
        const result = await this.mutations.addEntity({ canonical: label, type, aliases });
        this._closeModal();
        this.updateStats();
        if (result) {
          await this._selectAndFlyTo(result.eid);
        }
      }
    };

    this.el.modalOverlay.style.display = 'flex';
  }

  _showAddFactModal(subjectEid) {
    const options = [...this.graph.entities.values()]
      .map(e => `<option value="${esc(e.eid)}">${esc(e.label)}</option>`)
      .join('');

    const relationOptions = this.graph.relations
      .map(r => `<option value="${esc(r.name)}">`)
      .join('');

    this.el.modalTitle.textContent = 'New Fact';
    this.el.modalBody.innerHTML = `
      <div class="modal-field">
        <label>Subject</label>
        <select id="modalFieldSubject">
          <option value="">— pick entity —</option>
          ${options}
        </select>
      </div>
      <div class="modal-field">
        <label>Relation</label>
        <input id="modalFieldRelation" list="modalRelationList" placeholder="has_job, founded_by..." />
        <datalist id="modalRelationList">${relationOptions}</datalist>
      </div>
      <div class="modal-field">
        <label>Object</label>
        <input id="modalFieldObject" placeholder="value or entity EID" />
      </div>
      <div class="modal-field">
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input id="modalFieldObjIsEntity" type="checkbox" />
          <span style="text-transform:none">Object is an entity</span>
        </label>
      </div>
    `;

    if (subjectEid) {
      setTimeout(() => {
        document.getElementById('modalFieldSubject').value = subjectEid;
      }, 50);
    }

    this.el.modalSave.onclick = async () => {
      const subjectEid = document.getElementById('modalFieldSubject').value;
      const relation = document.getElementById('modalFieldRelation').value.trim();
      const object = document.getElementById('modalFieldObject').value.trim();
      const objectIsEntity = document.getElementById('modalFieldObjIsEntity').checked;
      if (subjectEid && relation && object) {
        await this.mutations.addFact({
          subject_eid: subjectEid,
          relation,
          object,
          object_is_entity: objectIsEntity,
        });
        this._closeModal();
        this.updateStats();
      }
    };

    this.el.modalOverlay.style.display = 'flex';
  }

  _confirmDeleteEntity(eid, label) {
    this.el.modalTitle.textContent = 'Confirm Delete';
    this.el.modalBody.innerHTML = `<p style="color:var(--ink)">Delete <strong>${esc(label)}</strong> and all connected facts?</p>`;

    this.el.modalSave.textContent = 'Delete';
    this.el.modalSave.style.background = 'var(--neon-red)';

    this.el.modalSave.onclick = async () => {
      await this.mutations.deleteEntity(eid);
      this._closeModal();
      this.closeDetailPanel();
      this.renderer.selectedEid = null;
      this.renderer.clearHighlights();
      this.updateStats();
      this.el.modalSave.textContent = 'Save';
      this.el.modalSave.style.background = '';
    };

    this.el.modalOverlay.style.display = 'flex';
  }

  _confirmDeleteFact(fact) {
    this.el.modalTitle.textContent = 'Confirm Delete';
    const sl = this.graph.getEntity(fact.subject_eid)?.label || fact.subject_eid;
    const ol = this.graph.getEntity(fact.object_eid)?.label || fact.object_eid;
    this.el.modalBody.innerHTML = `<p style="color:var(--ink)">Delete fact <strong>${esc(sl)} → ${esc(fact.relation)} → ${esc(ol)}</strong>?</p>`;

    this.el.modalSave.textContent = 'Delete';
    this.el.modalSave.style.background = 'var(--neon-red)';

    this.el.modalSave.onclick = async () => {
      await this.mutations.deleteFact(fact);
      this._closeModal();
      this.updateStats();
      this.el.modalSave.textContent = 'Save';
      this.el.modalSave.style.background = '';
    };

    this.el.modalOverlay.style.display = 'flex';
  }

  _closeModal() {
    this.el.modalOverlay.style.display = 'none';
    this.el.modalSave.onclick = null;
  }

  showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    this.el.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transition = 'opacity 0.3s';
      setTimeout(() => toast.remove(), 300);
    }, 4000);
  }

  updateMinimap() {
    const canvas = this.el.minimapCanvas;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const mctx = canvas.getContext('2d');
    mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.renderer.drawMinimap(canvas, this.renderer.selectedEid);
  }
}

function esc(v) {
  return String(v ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}
