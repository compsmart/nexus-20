class NeuralNavigator {
  constructor() {
    this.canvas = document.getElementById('neuralCanvas');
    this.graph = new Graph();
    this.layout = new ForceLayout();
    this.renderer = new Renderer(this.canvas, this.graph, this.layout);
    this.animator = new Animator(this.renderer);
    this.mutations = new Mutations(this.graph, this.layout, this.renderer, null);
    this.hud = new Hud(this.graph, this.layout, this.renderer, this.animator, this.mutations);
    this.mutations.hud = this.hud;

    this.isPanning = false;
    this.panStart = { x: 0, y: 0 };
    this.viewportStart = { x: 0, y: 0 };

    this.lastFrameTime = 0;
    this.minimapCounter = 0;

    this._boundFrame = this._frame.bind(this);
    this._bindInput();
  }

  async init() {
    this._showLoading();

    try {
      await this.graph.loadIndex();
      this.layout.initialize(this.graph.entities, this.graph.facts, this.graph.schema);

      const bounds = this.layout.getBounds();
      this.renderer.viewport.x = (bounds.minX + bounds.maxX) / 2;
      this.renderer.viewport.y = (bounds.minY + bounds.maxY) / 2;

      const rangeX = bounds.maxX - bounds.minX;
      const rangeY = bounds.maxY - bounds.minY;
      const fitZoom = Math.min(
        this.renderer.width / (rangeX + 200),
        this.renderer.height / (rangeY + 200)
      );
      this.renderer.viewport.zoom = Math.min(1.0, fitZoom * 0.8);

      this.hud.updateStats();
      this._hideLoading();
    } catch (err) {
      this._hideLoading();
      this.hud.showToast('Failed to load memory: ' + err.message, 'danger');
    }

    requestAnimationFrame(this._boundFrame);
  }

  _showLoading() {
    const overlay = document.createElement('div');
    overlay.className = 'loading-overlay';
    overlay.id = 'loadingOverlay';
    overlay.innerHTML = `
      <div class="loading-spinner"></div>
      <div class="loading-text">Loading Neural Map...</div>
    `;
    document.body.appendChild(overlay);
  }

  _hideLoading() {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) overlay.remove();
  }

  _frame(now) {
    const dt = Math.min(50, now - this.lastFrameTime);
    this.lastFrameTime = now;

    if (!this.layout.settled) {
      this.layout._step(this.graph.entities, this.graph.facts);
      this.layout.iteration++;
      if (this.layout.alpha < this.layout.alphaMin) {
        this.layout.settled = true;
        const cacheKey = this.layout._cacheKey(this.graph.entities);
        this.layout._saveCache(cacheKey);
      }
    }

    this.animator.tick(now);

    this.renderer.render(dt / 1000);

    if (this.mutations.hasPendingAnimations()) {
      const ctx = this.renderer.ctx;
      this.mutations.tick(now, ctx);
    }

    this.minimapCounter++;
    if (this.minimapCounter % 30 === 0) {
      this.hud.updateMinimap();
    }

    this.hud.updateStats();

    requestAnimationFrame(this._boundFrame);
  }

  _bindInput() {
    const canvas = this.canvas;

    // Translate viewport-relative mouse coords into canvas-local coords.
    // Necessary now that the canvas is offset by the chat panel.
    const canvasXY = (e) => {
      const rect = canvas.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };

    canvas.addEventListener('mousedown', (e) => {
      if (e.button === 0) {
        this.isPanning = true;
        this.panStart = { x: e.clientX, y: e.clientY };
        this.viewportStart = { x: this.renderer.viewport.x, y: this.renderer.viewport.y };
        document.body.classList.add('panning');
      }
    });

    window.addEventListener('mousemove', (e) => {
      if (this.isPanning) {
        const dx = (e.clientX - this.panStart.x) / this.renderer.viewport.zoom;
        const dy = (e.clientY - this.panStart.y) / this.renderer.viewport.zoom;
        this.renderer.viewport.x = this.viewportStart.x - dx;
        this.renderer.viewport.y = this.viewportStart.y - dy;
      }

      const { x, y } = canvasXY(e);
      this.renderer.hoveredEid = this.renderer.hitTest(x, y);
      canvas.style.cursor = this.renderer.hoveredEid ? 'pointer' : (this.isPanning ? 'grabbing' : 'grab');
    });

    window.addEventListener('mouseup', (e) => {
      if (e.button === 0) {
        const moved = Math.abs(e.clientX - this.panStart.x) + Math.abs(e.clientY - this.panStart.y);
        if (moved < 5) {
          const { x, y } = canvasXY(e);
          this._handleClick(x, y);
        }
        this.isPanning = false;
        document.body.classList.remove('panning');
      }
    });

    canvas.addEventListener('dblclick', (e) => {
      const { x, y } = canvasXY(e);
      const eid = this.renderer.hitTest(x, y);
      if (eid) {
        this.renderer.selectedEid = eid;
        this.animator.flyTo(eid, this.layout);
        this.hud.openDetailPanel(eid);
      }
    });

    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const { x, y } = canvasXY(e);
      const worldBefore = this.renderer.screenToWorld(x, y);

      const zoomFactor = e.deltaY > 0 ? 0.9 : 1.1;
      this.renderer.viewport.zoom = Math.max(0.08, Math.min(5, this.renderer.viewport.zoom * zoomFactor));

      const worldAfter = this.renderer.screenToWorld(x, y);
      this.renderer.viewport.x -= (worldAfter.x - worldBefore.x);
      this.renderer.viewport.y -= (worldAfter.y - worldBefore.y);
    }, { passive: false });

    canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();

      const { x, y } = canvasXY(e);
      const eid = this.renderer.hitTest(x, y);
      const edge = this.renderer.hitTestEdge(x, y);

      if (eid) {
        this.renderer.selectedEid = eid;
        // Context menu uses viewport-relative coords for absolute positioning
        // — keep the original clientX/Y here.
        this.hud.showContextMenu(e.clientX, e.clientY, { type: 'entity', eid });
      } else if (edge) {
        this.hud.showContextMenu(e.clientX, e.clientY, { type: 'edge', fact: edge });
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') {
        if (e.key === 'Escape') {
          e.target.blur();
        }
        return;
      }

      const panSpeed = 30 / this.renderer.viewport.zoom;

      switch (e.key) {
        case 'w': case 'ArrowUp':
          this.renderer.viewport.y -= panSpeed;
          break;
        case 's': case 'ArrowDown':
          this.renderer.viewport.y += panSpeed;
          break;
        case 'a': case 'ArrowLeft':
          this.renderer.viewport.x -= panSpeed;
          break;
        case 'd': case 'ArrowRight':
          this.renderer.viewport.x += panSpeed;
          break;
        case '+': case '=':
          this.renderer.viewport.zoom = Math.min(5, this.renderer.viewport.zoom * 1.15);
          break;
        case '-':
          this.renderer.viewport.zoom = Math.max(0.08, this.renderer.viewport.zoom * 0.87);
          break;
        case 'Escape':
          if (this.animator.animating) {
            this.animator.cancel();
          }
          this.renderer.clearHighlights();
          this.hud.closeDetailPanel();
          this.hud.closeSearchPanel();
          this.el && (document.getElementById('queryResultCard').style.display = 'none');
          break;
        case 'Tab':
          e.preventDefault();
          this._cycleAnimMode();
          break;
        case 'f':
          const toggle = document.getElementById('autoFlyToggle');
          toggle.checked = !toggle.checked;
          break;
        case 'c':
          if (this.renderer.selectedEid) {
            const pos = this.layout.getPosition(this.renderer.selectedEid);
            if (pos) {
              this.renderer.viewport.x = pos.x;
              this.renderer.viewport.y = pos.y;
            }
          }
          break;
      }
    });

    document.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'f') {
        e.preventDefault();
        this.hud.toggleSearchPanel();
      }
    });

    window.addEventListener('resize', () => {
      this.renderer.resize();
    });

    const minimap = document.getElementById('minimap');
    minimap.addEventListener('click', (e) => {
      const rect = minimap.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      const bounds = this.layout.getBounds();
      const padding = 50;
      const rangeX = (bounds.maxX - bounds.minX) + padding * 2 || 1;
      const rangeY = (bounds.maxY - bounds.minY) + padding * 2 || 1;
      const scale = Math.min(rect.width / rangeX, rect.height / rangeY);

      this.renderer.viewport.x = (mx / scale) + bounds.minX - padding;
      this.renderer.viewport.y = (my / scale) + bounds.minY - padding;
    });
  }

  _handleClick(x, y) {
    const eid = this.renderer.hitTest(x, y);

    if (eid) {
      this.renderer.selectedEid = eid;
      this.renderer.clearHighlights();
      this.hud.openDetailPanel(eid);
    } else {
      this.renderer.selectedEid = null;
      this.hud.closeDetailPanel();
    }
  }

  _cycleAnimMode() {
    const modes = ['impulse', 'tunnel', 'trace', 'orbital', 'warp'];
    const current = modes.indexOf(this.animator.mode);
    const next = (current + 1) % modes.length;
    this.animator.setMode(modes[next]);

    document.querySelectorAll('.anim-mode-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.mode === modes[next]);
    });
  }
}

const navigator = new NeuralNavigator();
navigator.init();

// Boot the chat panel. Done after NeuralNavigator so Chat can reach the
// renderer/animator/graph for click-through highlighting from evidence rows.
window.layout = navigator.layout;  // legacy global used by chat.flyTo path
if (window.Chat) {
  window.chat = new window.Chat({
    renderer: navigator.renderer,
    animator: navigator.animator,
    graph: navigator.graph,
  });
}
