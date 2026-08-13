/* chat.js — left-panel chat module that streams memory-augmented replies.
 *
 * Wire of one user turn:
 *   1. Push user bubble.
 *   2. POST /api/chat/llm/stream with {message, session_id}.
 *   3. Read SSE events; render evidence list; stream tokens into the
 *      assistant bubble as they arrive.
 *   4. On evidence-row click, call renderer.setHighlightedPath() and
 *      animator.flyTo() to focus the corresponding entity in the graph.
 *
 * Session id: random UUID stored in localStorage so reloads keep memory
 * threading. Reset by Clear button.
 */
(function () {
  'use strict';

  const SESSION_KEY = 'nexus20.chat.session_id';
  const TRANSCRIPT_KEY = 'nexus20.chat.transcript.v1';

  function getSessionId() {
    let sid = localStorage.getItem(SESSION_KEY);
    if (!sid) {
      sid = (crypto.randomUUID && crypto.randomUUID()) ||
            ('s_' + Math.random().toString(36).slice(2) + Date.now().toString(36));
      localStorage.setItem(SESSION_KEY, sid);
    }
    return sid;
  }

  function newSessionId() {
    const sid = (crypto.randomUUID && crypto.randomUUID()) ||
                ('s_' + Math.random().toString(36).slice(2) + Date.now().toString(36));
    localStorage.setItem(SESSION_KEY, sid);
    return sid;
  }

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  class Chat {
    constructor({ renderer, animator, graph } = {}) {
      this.renderer = renderer || null;
      this.animator = animator || null;
      this.graph = graph || null;

      this.session_id = getSessionId();
      this.transcript = this._loadTranscript();
      this.streaming = false;

      this.transcriptEl = document.getElementById('chatTranscript');
      this.formEl = document.getElementById('chatForm');
      this.inputEl = document.getElementById('chatInput');
      this.sendBtn = document.getElementById('chatSendBtn');
      this.clearBtn = document.getElementById('chatClearBtn');
      this.bannerEl = document.getElementById('chatBanner');
      this.backendEl = document.getElementById('chatBackend');

      if (!this.formEl) {
        console.warn('[chat] no #chatForm in DOM; chat panel disabled');
        return;
      }

      this._bind();
      this._renderTranscript();
    }

    _bind() {
      this.formEl.addEventListener('submit', (e) => {
        e.preventDefault();
        this._send();
      });
      this.inputEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          this._send();
        }
      });
      this.inputEl.addEventListener('input', () => {
        this.inputEl.style.height = 'auto';
        this.inputEl.style.height = Math.min(140, this.inputEl.scrollHeight) + 'px';
      });
      this.clearBtn?.addEventListener('click', () => this._clear());
    }

    _clear() {
      this.transcript = [];
      this._saveTranscript();
      this.session_id = newSessionId();
      this.transcriptEl.innerHTML = '';
      const empty = el('div', 'chat-empty',
        "Conversation cleared. New session started.");
      this.transcriptEl.appendChild(empty);
    }

    _send() {
      if (this.streaming) return;
      const message = (this.inputEl.value || '').trim();
      if (!message) return;
      this.inputEl.value = '';
      this.inputEl.style.height = 'auto';

      this._addBubble('user', message);
      this._setStreaming(true);

      const assistantBubble = this._addBubble('assistant', '');
      this._streamReply(message, assistantBubble)
        .catch((err) => this._renderError(assistantBubble, err))
        .finally(() => this._setStreaming(false));
    }

    async _streamReply(message, bubble) {
      const ctrl = new AbortController();
      this._currentCtrl = ctrl;
      const res = await fetch('/api/chat/llm/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json',
                   'Accept': 'text/event-stream' },
        body: JSON.stringify({ message, session_id: this.session_id, mode: 'auto' }),
        signal: ctrl.signal,
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let textBuf = '';
      let evidenceFacts = [];
      let mode = null;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const blocks = buf.split('\n\n');
        buf = blocks.pop() || '';
        for (const block of blocks) {
          const trimmed = block.trim();
          if (!trimmed.startsWith('data:')) continue;
          let evt;
          try { evt = JSON.parse(trimmed.slice(5).trim()); } catch { continue; }
          if (evt.type === 'classify') {
            mode = evt.mode;
            if (mode === 'ingest') {
              this._setBubbleMeta(bubble,
                'Extracting facts from your message…');
            }
          } else if (evt.type === 'evidence') {
            evidenceFacts = evt.facts || [];
            this._setEvidence(bubble, evidenceFacts);
          } else if (evt.type === 'ingest_result') {
            this._setBubbleMeta(bubble,
              `Added ${evt.added_facts || 0} fact(s); ${evt.added_entities || 0} new entit${(evt.added_entities === 1) ? 'y' : 'ies'}.`);
          } else if (evt.type === 'token') {
            textBuf += evt.text;
            this._setBubbleText(bubble, textBuf);
          } else if (evt.type === 'done') {
            if (evt.backend && this.backendEl) {
              this.backendEl.textContent = evt.backend;
            }
          } else if (evt.type === 'error') {
            throw new Error(evt.message || 'unknown error');
          }
        }
      }
      // Persist
      this.transcript.push({ role: 'user', text: message });
      this.transcript.push({
        role: 'assistant',
        text: textBuf,
        evidence: evidenceFacts,
        mode,
      });
      this._saveTranscript();
    }

    // ── DOM helpers ─────────────────────────────────────────────────────

    _setStreaming(busy) {
      this.streaming = busy;
      if (this.sendBtn) this.sendBtn.disabled = busy;
      if (this.inputEl) this.inputEl.disabled = busy;
    }

    _addBubble(role, text, opts = {}) {
      // Clear empty placeholder on first message.
      const empty = this.transcriptEl.querySelector('.chat-empty');
      if (empty) empty.remove();

      const b = el('div', `chat-bubble role-${role}`);
      const r = el('div', 'chat-bubble-role', role.toUpperCase());
      const t = el('div', 'chat-bubble-text', text || '…');
      b.appendChild(r);
      b.appendChild(t);
      // Slot for evidence (only on assistant)
      if (role === 'assistant') {
        const ev = el('div', 'chat-evidence');
        ev.style.display = 'none';
        b.appendChild(ev);
      }
      this.transcriptEl.appendChild(b);
      this._scrollToBottom();
      return b;
    }

    _setBubbleText(bubble, text) {
      const t = bubble.querySelector('.chat-bubble-text');
      if (t) {
        t.textContent = text;
        this._scrollToBottom();
      }
    }

    _setBubbleMeta(bubble, meta) {
      let m = bubble.querySelector('.chat-bubble-meta');
      if (!m) {
        m = el('div', 'chat-bubble-meta');
        m.style.fontSize = '0.74rem';
        m.style.color = 'var(--muted)';
        m.style.fontStyle = 'italic';
        m.style.marginTop = '4px';
        bubble.appendChild(m);
      }
      m.textContent = meta;
    }

    _setEvidence(bubble, facts) {
      const ev = bubble.querySelector('.chat-evidence');
      if (!ev) return;
      ev.innerHTML = '';
      if (!facts || !facts.length) {
        ev.style.display = 'none';
        return;
      }
      ev.style.display = 'block';

      const toggle = el('button', 'chat-evidence-toggle',
        `▸ ${facts.length} fact${facts.length === 1 ? '' : 's'} retrieved`);
      const list = el('div', 'chat-evidence-list');
      facts.forEach((f) => {
        const item = el('div', 'chat-evidence-item');
        const subj = el('span', 'evi-subj', f.subject_label || f.subject || '?');
        const rel  = el('span', 'evi-rel',  ' — ' + ((f.relation || '').replace(/_/g, ' ')) + ' — ');
        const obj  = el('span', 'evi-obj',  f.object_label || f.object || '?');
        item.appendChild(subj);
        item.appendChild(rel);
        item.appendChild(obj);
        item.title = `score ${(f.score || 0).toFixed(3)} — click to focus in graph`;
        item.addEventListener('click', () => this._focusOnGraph(f));
        list.appendChild(item);
      });
      toggle.addEventListener('click', () => {
        const isOpen = list.classList.toggle('open');
        toggle.textContent = (isOpen ? '▾ ' : '▸ ') +
          `${facts.length} fact${facts.length === 1 ? '' : 's'} retrieved`;
      });
      ev.appendChild(toggle);
      ev.appendChild(list);
    }

    _renderError(bubble, err) {
      bubble.classList.remove('role-assistant');
      bubble.classList.add('role-error');
      const role = bubble.querySelector('.chat-bubble-role');
      if (role) role.textContent = 'ERROR';
      this._setBubbleText(bubble, String(err.message || err));
    }

    _focusOnGraph(fact) {
      if (!this.renderer || !this.animator) return;
      const eids = [fact.subject_eid, fact.object_eid].filter(Boolean);
      try {
        this.renderer.clearHighlights?.();
        this.renderer.setHighlightedPath?.(eids);
      } catch (e) { console.warn('[chat] highlight failed', e); }
      try {
        if (eids[0]) {
          this.animator.flyTo?.(eids[0], window.layout || null);
        }
      } catch (e) { /* noop */ }
    }

    _scrollToBottom() {
      requestAnimationFrame(() => {
        this.transcriptEl.scrollTop = this.transcriptEl.scrollHeight;
      });
    }

    // ── Transcript persistence (localStorage) ──────────────────────────

    _loadTranscript() {
      try {
        const raw = localStorage.getItem(TRANSCRIPT_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed : [];
      } catch { return []; }
    }

    _saveTranscript() {
      try {
        // cap at 80 entries to stay under localStorage quota
        const slim = this.transcript.slice(-80);
        localStorage.setItem(TRANSCRIPT_KEY, JSON.stringify(slim));
      } catch { /* quota? skip */ }
    }

    _renderTranscript() {
      if (!this.transcript.length) return;
      const empty = this.transcriptEl.querySelector('.chat-empty');
      if (empty) empty.remove();
      for (const m of this.transcript) {
        const b = this._addBubble(m.role, m.text);
        if (m.role === 'assistant' && Array.isArray(m.evidence)) {
          this._setEvidence(b, m.evidence);
        }
      }
    }
  }

  window.Chat = Chat;
})();
