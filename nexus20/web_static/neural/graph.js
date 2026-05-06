class Graph {
  constructor() {
    this.entities = new Map();
    this.facts = [];
    this.relations = [];
    this.schema = null;
    this._neighborhoodCache = new Map();
    this._cacheMaxSize = 50;
  }

  async loadIndex() {
    const res = await fetch('/api/graph/index');
    const data = await res.json();

    this.entities.clear();
    for (const e of data.entities) {
      this.entities.set(e.eid, {
        eid: e.eid,
        label: e.label,
        type: e.type,
        degree: e.degree,
        x: 0, y: 0,
      });
    }

    this.relations = data.relations;
    this.schema = data.schema;

    const factsRes = await fetch('/api/facts');
    const factsData = await factsRes.json();
    this.facts = factsData.facts;

    return this;
  }

  async fetchNeighborhood(eid) {
    if (this._neighborhoodCache.has(eid)) {
      return this._neighborhoodCache.get(eid);
    }
    const res = await fetch(`/api/graph/neighborhood?eid=${encodeURIComponent(eid)}`);
    const data = await res.json();
    this._neighborhoodCache.set(eid, data);
    if (this._neighborhoodCache.size > this._cacheMaxSize) {
      const first = this._neighborhoodCache.keys().next().value;
      this._neighborhoodCache.delete(first);
    }
    return data;
  }

  async search(query, limit = 50) {
    const res = await fetch(`/api/graph/search?q=${encodeURIComponent(query)}&limit=${limit}`);
    return res.json();
  }

  localSearch(query) {
    const q = query.toLowerCase().trim();
    if (!q) return { entities: [], facts: [] };

    const entityResults = [];
    for (const [eid, e] of this.entities) {
      let score = 0;
      if (e.label.toLowerCase() === q) score = 1.0;
      else if (e.label.toLowerCase().startsWith(q)) score = 0.85;
      else if (q.includes(e.label.toLowerCase())) score = 0.6;
      else if (e.label.toLowerCase().includes(q)) score = 0.7;
      if (e.type && e.type.toLowerCase().includes(q)) score = Math.max(score, 0.4);
      if (eid.toLowerCase().includes(q)) score = Math.max(score, 0.3);
      if (score > 0) {
        entityResults.push({ ...e, score });
      }
    }
    entityResults.sort((a, b) => b.score - a.score);

    const factResults = [];
    for (const f of this.facts) {
      const text = `${f.subject_label} ${f.relation} ${f.object_label}`.toLowerCase();
      let score = 0;
      if (text.includes(q)) score = 0.6;
      if (f.relation.toLowerCase() === q) score = Math.max(score, 0.9);
      if (f.subject_label.toLowerCase().includes(q) || f.object_label.toLowerCase().includes(q)) {
        score = Math.max(score, 0.75);
      }
      if (score > 0) {
        factResults.push({ ...f, score });
      }
    }
    factResults.sort((a, b) => b.score - a.score);

    return { entities: entityResults.slice(0, 50), facts: factResults.slice(0, 50) };
  }

  async deleteEntity(eid) {
    const res = await fetch(`/api/entities/${encodeURIComponent(eid)}`, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Delete failed');
    }
    this.invalidateCache(eid);
    return res.json();
  }

  async patchEntity(eid, updates) {
    const res = await fetch(`/api/entities/${encodeURIComponent(eid)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updates),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Update failed');
    }
    this.invalidateCache(eid);
    return res.json();
  }

  async deleteFact(payload) {
    const res = await fetch('/api/facts/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Delete failed');
    }
    this.invalidateCache(payload.subject_eid);
    this.invalidateCache(payload.object_eid);
    return res.json();
  }

  async patchFact(payload) {
    const res = await fetch('/api/facts/patch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Update failed');
    }
    return res.json();
  }

  async addEntity(payload) {
    const res = await fetch('/api/entities', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Add failed');
    }
    return res.json();
  }

  async addFact(payload) {
    const res = await fetch('/api/facts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Add failed');
    }
    return res.json();
  }

  async ingestText(text, domain) {
    const res = await fetch('/api/ingest/text', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, domain: domain || 'text' }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Ingest failed');
    }
    return res.json();
  }

  async ingestTextPreview(text, domain) {
    const res = await fetch('/api/ingest/text/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, domain: domain || 'text' }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Preview failed');
    }
    return res.json();
  }

  ingestTextPreviewStream(text, domain, onEvent) {
    return new Promise((resolve, reject) => {
      let finalResult = null;
      const ctrl = new AbortController();
      fetch('/api/ingest/text/preview/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, domain: domain || 'text' }),
        signal: ctrl.signal,
      }).then(res => {
        if (!res.ok) {
          res.json().then(e => reject(new Error(e.error || 'Stream failed'))).catch(reject);
          return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        function pump() {
          reader.read().then(({ done, value }) => {
            if (done) { resolve(finalResult); return; }
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';
            for (const line of lines) {
              if (line.startsWith('data: ')) {
                try {
                  const evt = JSON.parse(line.slice(6));
                  onEvent(evt);
                  if (evt.type === 'result') finalResult = evt;
                  if (evt.type === 'error') reject(new Error(evt.message));
                } catch (_) {}
              }
            }
            pump();
          }).catch(reject);
        }
        pump();
      }).catch(reject);
    });
  }

  async runQuery(question) {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Query failed');
    }
    return res.json();
  }

  invalidateCache(eid) {
    if (eid) this._neighborhoodCache.delete(eid);
  }

  async refresh() {
    this._neighborhoodCache.clear();
    return this.loadIndex();
  }

  getEntity(eid) {
    return this.entities.get(eid);
  }

  getEntitiesByType(type) {
    const result = [];
    for (const [, e] of this.entities) {
      if (e.type === type) result.push(e);
    }
    return result;
  }

  getFactsFor(eid) {
    return this.facts.filter(
      f => f.subject_eid === eid || f.object_eid === eid
    );
  }

  getConnectedEntities(eid) {
    const connected = new Set();
    for (const f of this.facts) {
      if (f.subject_eid === eid) connected.add(f.object_eid);
      if (f.object_eid === eid) connected.add(f.subject_eid);
    }
    return [...connected];
  }
}
