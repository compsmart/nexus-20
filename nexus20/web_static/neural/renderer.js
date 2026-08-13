const TYPE_COLORS = {
  person: '#00d4ff',
  company: '#00ff88',
  organization: '#00ff88',
  city: '#ffaa00',
  country: '#bf5fff',
  technology: '#ff7eb3',
  product: '#7ee8fa',
  event: '#ffa3c4',
  _default: '#c8d6f0',
};

class Renderer {
  constructor(canvas, graph, layout) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.graph = graph;
    this.layout = layout;

    this.viewport = { x: 0, y: 0, zoom: 1 };
    this.selectedEid = null;
    this.hoveredEid = null;
    this.highlightedPath = [];
    this.highlightedEdges = [];
    this.pathAnimProgress = 0;
    this.particles = [];
    this.particlePool = [];
    this.time = 0;

    this.bufferFactor = 0.2;

    this.dpr = window.devicePixelRatio || 1;
    this._resizeCanvas();

    this.gridOpacity = 0.06;
    this.gridSpacing = 40;
  }

  _resizeCanvas() {
    // Canvas occupies the right side; chat panel takes a slice on the left.
    // Read the actual rendered size from the canvas's bounding box rather
    // than the viewport so the chat panel's CSS reservation is honored.
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    this.canvas.width = w * this.dpr;
    this.canvas.height = h * this.dpr;
    this.canvas.style.width = w + 'px';
    this.canvas.style.height = h + 'px';
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.width = w;
    this.height = h;
  }

  resize() {
    this._resizeCanvas();
  }

  worldToScreen(wx, wy) {
    const sx = (wx - this.viewport.x) * this.viewport.zoom + this.width / 2;
    const sy = (wy - this.viewport.y) * this.viewport.zoom + this.height / 2;
    return { x: sx, y: sy };
  }

  screenToWorld(sx, sy) {
    const wx = (sx - this.width / 2) / this.viewport.zoom + this.viewport.x;
    const wy = (sy - this.height / 2) / this.viewport.zoom + this.viewport.y;
    return { x: wx, y: wy };
  }

  getVisibleBounds() {
    const halfW = (this.width / 2) / this.viewport.zoom;
    const halfH = (this.height / 2) / this.viewport.zoom;
    const buf = Math.max(halfW, halfH) * this.bufferFactor;
    return {
      minX: this.viewport.x - halfW - buf,
      minY: this.viewport.y - halfH - buf,
      maxX: this.viewport.x + halfW + buf,
      maxY: this.viewport.y + halfH + buf,
    };
  }

  getEntityColor(type) {
    return TYPE_COLORS[type] || TYPE_COLORS._default;
  }

  getNeuronRadius(degree) {
    return Math.max(6, 6 + Math.log2(degree + 1) * 3.5);
  }

  render(dt) {
    this.time += dt;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);

    this._drawBackground(ctx);

    const bounds = this.getVisibleBounds();

    const visibleFacts = [];
    const drawnEdges = new Set();
    for (const f of this.graph.facts) {
      const posS = this.layout.getPosition(f.subject_eid);
      const posO = this.layout.getPosition(f.object_eid);
      if (!posS || !posO) continue;
      const inS = posS.x >= bounds.minX && posS.x <= bounds.maxX && posS.y >= bounds.minY && posS.y <= bounds.maxY;
      const inO = posO.x >= bounds.minX && posO.x <= bounds.maxX && posO.y >= bounds.minY && posO.y <= bounds.maxY;
      if (!inS && !inO) continue;

      const edgeKey = `${f.subject_eid}|${f.relation}|${f.object_eid}`;
      if (drawnEdges.has(edgeKey)) continue;
      drawnEdges.add(edgeKey);
      visibleFacts.push(f);
    }

    this._drawEdges(ctx, visibleFacts, bounds);

    if (this.highlightedEdges.length > 0) {
      this._drawHighlightedEdges(ctx);
    }

    if (this.highlightedPath.length > 1) {
      this._drawPathAnimation(ctx);
    }

    this._updateParticles(ctx, dt);
    this._drawParticles(ctx);

    const visibleEntities = [];
    for (const [eid, pos] of this.layout.getAllPositions()) {
      if (pos.x < bounds.minX || pos.x > bounds.maxX || pos.y < bounds.minY || pos.y > bounds.maxY) continue;
      const entity = this.graph.getEntity(eid);
      if (!entity) continue;
      visibleEntities.push({ eid, entity, pos });
    }

    this._drawNeurons(ctx, visibleEntities, bounds);

    if (this.viewport.zoom > 0.3) {
      this._drawTypeLabels(ctx, bounds);
    }
  }

  _drawBackground(ctx) {
    ctx.fillStyle = '#0a0e1a';
    ctx.fillRect(0, 0, this.width, this.height);

    if (this.viewport.zoom > 0.15) {
      ctx.save();
      const spacing = this.gridSpacing * this.viewport.zoom;
      if (spacing > 8) {
        const offsetX = (-this.viewport.x * this.viewport.zoom + this.width / 2) % spacing;
        const offsetY = (-this.viewport.y * this.viewport.zoom + this.height / 2) % spacing;
        ctx.fillStyle = `rgba(0, 212, 255, ${this.gridOpacity * Math.min(1, this.viewport.zoom)})`;
        for (let x = offsetX; x < this.width; x += spacing) {
          for (let y = offsetY; y < this.height; y += spacing) {
            ctx.beginPath();
            ctx.arc(x, y, 1, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
      ctx.restore();
    }
  }

  _drawEdges(ctx, facts, bounds) {
    ctx.save();
    for (const f of facts) {
      const posS = this.layout.getPosition(f.subject_eid);
      const posO = this.layout.getPosition(f.object_eid);
      if (!posS || !posO) continue;

      const ss = this.worldToScreen(posS.x, posS.y);
      const so = this.worldToScreen(posO.x, posO.y);

      const distCenter = Math.sqrt(
        Math.pow((ss.x + so.x) / 2 - this.width / 2, 2) +
        Math.pow((ss.y + so.y) / 2 - this.height / 2, 2)
      );
      const maxDist = Math.sqrt(this.width * this.width + this.height * this.height) / 2;
      const opacity = Math.max(0.05, 0.25 - (distCenter / maxDist) * 0.2);

      const isHighlighted =
        this.highlightedPath.includes(f.subject_eid) && this.highlightedPath.includes(f.object_eid);

      if (isHighlighted) continue;

      const dx = so.x - ss.x;
      const dy = so.y - ss.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const midX = (ss.x + so.x) / 2;
      const midY = (ss.y + so.y) / 2;
      const curveOffset = Math.min(dist * 0.1, 30);
      const cpX = midX + (-dy / dist) * curveOffset;
      const cpY = midY + (dx / dist) * curveOffset;

      ctx.beginPath();
      ctx.moveTo(ss.x, ss.y);
      ctx.quadraticCurveTo(cpX, cpY, so.x, so.y);
      ctx.strokeStyle = `rgba(90, 106, 138, ${opacity})`;
      ctx.lineWidth = Math.max(0.5, 1 * this.viewport.zoom);
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawHighlightedEdges(ctx) {
    ctx.save();
    for (const edge of this.highlightedEdges) {
      const posS = this.layout.getPosition(edge.subject_eid);
      const posO = this.layout.getPosition(edge.object_eid);
      if (!posS || !posO) continue;

      const ss = this.worldToScreen(posS.x, posS.y);
      const so = this.worldToScreen(posO.x, posO.y);

      const dx = so.x - ss.x;
      const dy = so.y - ss.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const midX = (ss.x + so.x) / 2;
      const midY = (ss.y + so.y) / 2;
      const curveOffset = Math.min(dist * 0.1, 30);
      const cpX = midX + (-dy / dist) * curveOffset;
      const cpY = midY + (dx / dist) * curveOffset;

      const pulse = 0.5 + 0.5 * Math.sin(this.time * 4);
      ctx.beginPath();
      ctx.moveTo(ss.x, ss.y);
      ctx.quadraticCurveTo(cpX, cpY, so.x, so.y);
      ctx.strokeStyle = edge.color || `rgba(0, 212, 255, ${0.6 + pulse * 0.4})`;
      ctx.lineWidth = Math.max(2, 3 * this.viewport.zoom);
      ctx.shadowColor = edge.color || '#00d4ff';
      ctx.shadowBlur = 12;
      ctx.stroke();
      ctx.shadowBlur = 0;
    }
    ctx.restore();
  }

  _drawPathAnimation(ctx) {
    if (this.highlightedPath.length < 2) return;
    ctx.save();

    for (let i = 0; i < this.highlightedPath.length - 1; i++) {
      const posS = this.layout.getPosition(this.highlightedPath[i]);
      const posO = this.layout.getPosition(this.highlightedPath[i + 1]);
      if (!posS || !posO) continue;

      const ss = this.worldToScreen(posS.x, posS.y);
      const so = this.worldToScreen(posO.x, posO.y);

      const pulse = 0.5 + 0.5 * Math.sin(this.time * 5 + i * 1.5);

      ctx.beginPath();
      ctx.moveTo(ss.x, ss.y);
      ctx.lineTo(so.x, so.y);
      ctx.strokeStyle = `rgba(0, 255, 136, ${0.5 + pulse * 0.5})`;
      ctx.lineWidth = Math.max(3, 4 * this.viewport.zoom);
      ctx.shadowColor = '#00ff88';
      ctx.shadowBlur = 20;
      ctx.stroke();
      ctx.shadowBlur = 0;

      this._spawnParticleAlongLine(ss.x, ss.y, so.x, so.y, '#00ff88');
    }

    for (let i = 0; i < this.highlightedPath.length; i++) {
      const pos = this.layout.getPosition(this.highlightedPath[i]);
      if (!pos) continue;
      const sp = this.worldToScreen(pos.x, pos.y);
      const ring = Math.max(20, 30 * this.viewport.zoom) + Math.sin(this.time * 3 + i) * 5;

      ctx.beginPath();
      ctx.arc(sp.x, sp.y, ring, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(0, 255, 136, ${0.3 + 0.2 * Math.sin(this.time * 3)})`;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    ctx.restore();
  }

  _drawNeurons(ctx, visibleEntities, bounds) {
    ctx.save();
    for (const { eid, entity, pos } of visibleEntities) {
      const sp = this.worldToScreen(pos.x, pos.y);
      if (sp.x < -50 || sp.x > this.width + 50 || sp.y < -50 || sp.y > this.height + 50) continue;

      const radius = this.getNeuronRadius(entity.degree) * Math.max(0.6, Math.min(1.2, this.viewport.zoom));
      const color = this.getEntityColor(entity.type);
      const isSelected = eid === this.selectedEid;
      const isHovered = eid === this.hoveredEid;
      const isHighlighted = this.highlightedPath.includes(eid);

      ctx.save();
      if (isSelected || isHighlighted) {
        const pulse = 1 + 0.15 * Math.sin(this.time * 4);
        ctx.shadowColor = color;
        ctx.shadowBlur = 25;
        ctx.beginPath();
        ctx.arc(sp.x, sp.y, radius * pulse + 4, 0, Math.PI * 2);
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.shadowBlur = 0;
      } else if (isHovered) {
        ctx.shadowColor = color;
        ctx.shadowBlur = 15;
      }

      const gradient = ctx.createRadialGradient(sp.x, sp.y, 0, sp.x, sp.y, radius);
      gradient.addColorStop(0, color);
      gradient.addColorStop(0.7, color + 'aa');
      gradient.addColorStop(1, color + '33');
      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, radius, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#0a0e1a';
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, radius * 0.35, 0, Math.PI * 2);
      ctx.fill();

      ctx.restore();

      if (this.viewport.zoom > 0.55) {
        const labelY = sp.y + radius + 12;
        const maxWidth = 120;
        ctx.font = `${Math.max(9, 11 * this.viewport.zoom)}px Inter, system-ui, sans-serif`;
        ctx.fillStyle = isSelected || isHighlighted ? '#e0e8ff' : 'rgba(192, 208, 240, 0.6)';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        const label = entity.label;
        if (ctx.measureText(label).width > maxWidth) {
          let truncated = label;
          while (ctx.measureText(truncated + '...').width > maxWidth && truncated.length > 3) {
            truncated = truncated.slice(0, -1);
          }
          ctx.fillText(truncated + '...', sp.x, labelY);
        } else {
          ctx.fillText(label, sp.x, labelY);
        }
      }
    }
    ctx.restore();
  }

  _drawTypeLabels(ctx, bounds) {
    ctx.save();
    ctx.font = '12px Inter, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const [type, center] of this.layout.typeCenters) {
      const sp = this.worldToScreen(center.x, center.y);
      if (sp.x < -100 || sp.x > this.width + 100 || sp.y < -100 || sp.y > this.height + 100) continue;
      const color = this.getEntityColor(type);
      ctx.fillStyle = color + '44';
      ctx.font = '600 11px Inter, system-ui, sans-serif';
      ctx.letterSpacing = '0.08em';
      ctx.fillText(type.toUpperCase(), sp.x, sp.y - 20);
    }
    ctx.restore();
  }

  _spawnParticleAlongLine(x1, y1, x2, y2, color) {
    if (this.particles.length > 200) return;
    const t = Math.random();
    this.particles.push({
      x: x1 + (x2 - x1) * t,
      y: y1 + (y2 - y1) * t,
      vx: (x2 - x1) * 0.002 + (Math.random() - 0.5) * 0.3,
      vy: (y2 - y1) * 0.002 + (Math.random() - 0.5) * 0.3,
      life: 1.0,
      decay: 0.02 + Math.random() * 0.02,
      color,
      size: 1.5 + Math.random() * 1.5,
    });
  }

  _updateParticles(ctx, dt) {
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.x += p.vx;
      p.y += p.vy;
      p.life -= p.decay;
      if (p.life <= 0) {
        this.particles.splice(i, 1);
      }
    }
  }

  _drawParticles(ctx) {
    ctx.save();
    for (const p of this.particles) {
      ctx.globalAlpha = p.life;
      ctx.fillStyle = p.color;
      ctx.shadowColor = p.color;
      ctx.shadowBlur = 6;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.shadowBlur = 0;
    ctx.restore();
  }

  drawMinimap(minimapCanvas, selectedEid) {
    const mctx = minimapCanvas.getContext('2d');
    const mw = minimapCanvas.width;
    const mh = minimapCanvas.height;
    mctx.clearRect(0, 0, mw, mh);
    mctx.fillStyle = '#0a0e1a';
    mctx.fillRect(0, 0, mw, mh);

    const bounds = this.layout.getBounds();
    const padding = 50;
    const rangeX = (bounds.maxX - bounds.minX) + padding * 2 || 1;
    const rangeY = (bounds.maxY - bounds.minY) + padding * 2 || 1;
    const scale = Math.min(mw / rangeX, mh / rangeY);

    const offsetX = (mw - rangeX * scale) / 2 - bounds.minX * scale + padding * scale;
    const offsetY = (mh - rangeY * scale) / 2 - bounds.minY * scale + padding * scale;

    for (const f of this.graph.facts) {
      const posS = this.layout.getPosition(f.subject_eid);
      const posO = this.layout.getPosition(f.object_eid);
      if (!posS || !posO) continue;
      mctx.beginPath();
      mctx.moveTo(posS.x * scale + offsetX, posS.y * scale + offsetY);
      mctx.lineTo(posO.x * scale + offsetX, posO.y * scale + offsetY);
      mctx.strokeStyle = 'rgba(90, 106, 138, 0.15)';
      mctx.lineWidth = 0.5;
      mctx.stroke();
    }

    for (const [eid, pos] of this.layout.getAllPositions()) {
      const entity = this.graph.getEntity(eid);
      if (!entity) continue;
      const mx = pos.x * scale + offsetX;
      const my = pos.y * scale + offsetY;
      mctx.fillStyle = eid === selectedEid
        ? '#ffffff'
        : this.getEntityColor(entity.type) + '88';
      mctx.beginPath();
      mctx.arc(mx, my, eid === selectedEid ? 3 : 1.5, 0, Math.PI * 2);
      mctx.fill();
    }

    const vpLeft = (this.viewport.x - this.width / 2 / this.viewport.zoom) * scale + offsetX;
    const vpTop = (this.viewport.y - this.height / 2 / this.viewport.zoom) * scale + offsetY;
    const vpW = this.width * scale / this.viewport.zoom;
    const vpH = this.height * scale / this.viewport.zoom;
    mctx.strokeStyle = '#00d4ff';
    mctx.lineWidth = 1;
    mctx.strokeRect(vpLeft, vpTop, vpW, vpH);
  }

  hitTest(screenX, screenY) {
    const world = this.screenToWorld(screenX, screenY);
    let closest = null;
    let closestDist = Infinity;

    for (const [eid, pos] of this.layout.getAllPositions()) {
      const entity = this.graph.getEntity(eid);
      if (!entity) continue;
      const dx = world.x - pos.x;
      const dy = world.y - pos.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const radius = this.getNeuronRadius(entity.degree) * 1.5;
      if (dist < radius && dist < closestDist) {
        closest = eid;
        closestDist = dist;
      }
    }

    return closest;
  }

  hitTestEdge(screenX, screenY) {
    const world = this.screenToWorld(screenX, screenY);
    const threshold = 10 / this.viewport.zoom;

    for (const f of this.graph.facts) {
      const posS = this.layout.getPosition(f.subject_eid);
      const posO = this.layout.getPosition(f.object_eid);
      if (!posS || !posO) continue;

      const dx = posO.x - posS.x;
      const dy = posO.y - posS.y;
      const len = Math.sqrt(dx * dx + dy * dy);
      if (len < 1) continue;

      const t = Math.max(0, Math.min(1,
        ((world.x - posS.x) * dx + (world.y - posS.y) * dy) / (len * len)
      ));
      const projX = posS.x + t * dx;
      const projY = posS.y + t * dy;
      const dist = Math.sqrt((world.x - projX) ** 2 + (world.y - projY) ** 2);

      if (dist < threshold) {
        return f;
      }
    }
    return null;
  }

  setHighlightedPath(eids) {
    this.highlightedPath = eids;
  }

  setHighlightedEdges(edges) {
    this.highlightedEdges = edges;
  }

  clearHighlights() {
    this.highlightedPath = [];
    this.highlightedEdges = [];
    this.particles = [];
  }
}
