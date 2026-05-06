class Mutations {
  constructor(graph, layout, renderer, hud) {
    this.graph = graph;
    this.layout = layout;
    this.renderer = renderer;
    this.hud = hud;

    this.pendingAnimations = [];
  }

  async deleteEntity(eid) {
    const entity = this.graph.getEntity(eid);
    if (!entity) return;

    try {
      const result = await this.graph.deleteEntity(eid);
      this._animateEntityDissolve(eid);
      await this.graph.refresh();
      this._updateLayoutFromGraph();
      this.hud.showToast(`Deleted "${entity.label}" and ${result.deleted_facts} fact(s)`, 'success');
      if (this.renderer.selectedEid === eid) {
        this.renderer.selectedEid = null;
        this.hud.closeDetailPanel();
      }
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
    }
  }

  async patchEntity(eid, updates) {
    try {
      const result = await this.graph.patchEntity(eid, updates);
      this._animateEntityFlash(eid);
      await this.graph.refresh();
      const entity = this.graph.getEntity(eid);
      if (entity) {
        Object.assign(entity, result);
      }
      this.hud.showToast(`Updated "${result.label}"`, 'success');
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
    }
  }

  async deleteFact(fact) {
    try {
      const result = await this.graph.deleteFact({
        subject_eid: fact.subject_eid,
        relation: fact.relation,
        object_eid: fact.object_eid,
      });
      this._animateEdgeDissolve(fact);
      await this.graph.refresh();
      this.hud.showToast(`Deleted fact: ${result.deleted_fact.subject_label} → ${result.deleted_fact.object_label}`, 'success');
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
    }
  }

  async patchFact(fact, updates) {
    try {
      const result = await this.graph.patchFact({
        subject_eid: fact.subject_eid,
        relation: fact.relation,
        object_eid: fact.object_eid,
        ...updates,
      });
      await this.graph.refresh();
      this.hud.showToast(`Updated fact`, 'success');
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
    }
  }

  async addEntity(payload) {
    try {
      const result = await this.graph.addEntity(payload);
      await this.graph.refresh();
      this._updateLayoutFromGraph();
      const newEntity = this.graph.getEntity(result.eid);
      if (newEntity) {
        this._animateEntityMaterialize(result.eid);
      }
      this.hud.showToast(`Created entity "${result.label}"`, 'success');
      return result;
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
    }
  }

  async addFact(payload) {
    try {
      const result = await this.graph.addFact(payload);
      await this.graph.refresh();
      this._animateEdgeCreate(payload.subject_eid, payload.object_eid || payload.object);
      this.hud.showToast(`Added fact: ${result.fact.subject_label} → ${result.fact.object}`, 'success');
      return result;
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
    }
  }

  async ingestText(text, domain) {
    try {
      const result = await this.graph.ingestText(text, domain);
      await this.graph.refresh();
      this._updateLayoutFromGraph();
      const count = result.added_facts || 0;
      this.hud.showToast(`Ingested ${count} fact(s), ${result.added_entities || 0} new entit(ies)`, 'success');
      return result;
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
    }
  }

  async ingestTextPreview(text, domain) {
    try {
      return await this.graph.ingestTextPreview(text, domain);
    } catch (err) {
      this.hud.showToast(err.message, 'danger');
      return null;
    }
  }

  _updateLayoutFromGraph() {
    for (const [eid, entity] of this.graph.entities) {
      if (!this.layout.getPosition(eid)) {
        this.layout.addEntity(eid, entity);
      }
    }
    const layoutEids = new Set([...this.layout.getAllPositions().keys()]);
    for (const eid of layoutEids) {
      if (!this.graph.entities.has(eid)) {
        this.layout.removeEntity(eid);
      }
    }
  }

  _animateEntityDissolve(eid) {
    this.pendingAnimations.push({
      type: 'dissolve',
      eid,
      startTime: performance.now(),
      duration: 500,
    });
  }

  _animateEntityFlash(eid) {
    this.pendingAnimations.push({
      type: 'flash',
      eid,
      startTime: performance.now(),
      duration: 300,
    });
  }

  _animateEntityMaterialize(eid) {
    this.pendingAnimations.push({
      type: 'materialize',
      eid,
      startTime: performance.now(),
      duration: 600,
    });
  }

  _animateEdgeDissolve(fact) {
    this.pendingAnimations.push({
      type: 'edge-dissolve',
      fact,
      startTime: performance.now(),
      duration: 400,
    });
  }

  _animateEdgeCreate(subjectEid, objectEid) {
    this.pendingAnimations.push({
      type: 'edge-create',
      subjectEid,
      objectEid,
      startTime: performance.now(),
      duration: 500,
    });
  }

  tick(now, ctx) {
    for (let i = this.pendingAnimations.length - 1; i >= 0; i--) {
      const anim = this.pendingAnimations[i];
      const t = (now - anim.startTime) / anim.duration;
      if (t >= 1) {
        this.pendingAnimations.splice(i, 1);
        continue;
      }
      this._renderAnimation(ctx, anim, t);
    }
  }

  _renderAnimation(ctx, anim, t) {
    const renderer = this.renderer;

    if (anim.type === 'dissolve') {
      const pos = this.layout.getPosition(anim.eid);
      if (!pos) return;
      const sp = renderer.worldToScreen(pos.x, pos.y);
      const entity = this.graph.getEntity(anim.eid);
      const radius = entity ? renderer.getNeuronRadius(entity.degree) : 8;
      const scale = 1 - t;
      ctx.save();
      ctx.globalAlpha = scale;
      ctx.fillStyle = '#ff3366';
      ctx.shadowColor = '#ff3366';
      ctx.shadowBlur = 30 * (1 - t);
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, radius * scale * 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    if (anim.type === 'flash') {
      const pos = this.layout.getPosition(anim.eid);
      if (!pos) return;
      const sp = renderer.worldToScreen(pos.x, pos.y);
      const entity = this.graph.getEntity(anim.eid);
      const radius = entity ? renderer.getNeuronRadius(entity.degree) : 8;
      const scale = 1 + 0.3 * Math.sin(t * Math.PI);
      ctx.save();
      ctx.globalAlpha = 1 - t * 0.7;
      ctx.strokeStyle = '#00d4ff';
      ctx.shadowColor = '#00d4ff';
      ctx.shadowBlur = 20;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, radius * scale + 8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    if (anim.type === 'materialize') {
      const pos = this.layout.getPosition(anim.eid);
      if (!pos) return;
      const sp = renderer.worldToScreen(pos.x, pos.y);
      const entity = this.graph.getEntity(anim.eid);
      const radius = entity ? renderer.getNeuronRadius(entity.degree) : 8;
      const scale = t;
      const ringRadius = radius * 3 * (1 - t);

      ctx.save();
      ctx.globalAlpha = t;
      ctx.fillStyle = '#00ff88';
      ctx.shadowColor = '#00ff88';
      ctx.shadowBlur = 25;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, radius * scale, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.save();
      ctx.globalAlpha = 1 - t;
      ctx.strokeStyle = '#00ff88';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, ringRadius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    if (anim.type === 'edge-dissolve') {
      const posS = this.layout.getPosition(anim.fact.subject_eid);
      const posO = this.layout.getPosition(anim.fact.object_eid);
      if (!posS || !posO) return;
      const ss = renderer.worldToScreen(posS.x, posS.y);
      const so = renderer.worldToScreen(posO.x, posO.y);
      ctx.save();
      ctx.globalAlpha = 1 - t;
      ctx.strokeStyle = '#ff3366';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ss.x, ss.y);
      ctx.lineTo(
        ss.x + (so.x - ss.x) * (1 - t),
        ss.y + (so.y - ss.y) * (1 - t)
      );
      ctx.stroke();
      ctx.restore();
    }

    if (anim.type === 'edge-create') {
      const posS = this.layout.getPosition(anim.subjectEid);
      const posO = this.layout.getPosition(anim.objectEid);
      if (!posS || !posO) return;
      const ss = renderer.worldToScreen(posS.x, posS.y);
      const so = renderer.worldToScreen(posO.x, posO.y);
      ctx.save();
      ctx.strokeStyle = '#00ff88';
      ctx.shadowColor = '#00ff88';
      ctx.shadowBlur = 10;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ss.x, ss.y);
      ctx.lineTo(
        ss.x + (so.x - ss.x) * t,
        ss.y + (so.y - ss.y) * t
      );
      ctx.stroke();
      ctx.restore();
    }
  }

  hasPendingAnimations() {
    return this.pendingAnimations.length > 0;
  }
}
