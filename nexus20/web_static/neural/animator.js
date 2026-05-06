class Animator {
  constructor(renderer) {
    this.renderer = renderer;
    this.mode = localStorage.getItem('nexus-anim-mode') || 'impulse';
    this.animating = false;
    this.cancelled = false;

    this.startViewport = null;
    this.endViewport = null;
    this.startTime = 0;
    this.duration = 800;

    this.chainPath = [];
    this.chainIndex = 0;
    this.chainWaitUntil = 0;
  }

  setMode(mode) {
    this.mode = mode;
    localStorage.setItem('nexus-anim-mode', mode);
  }

  async flyTo(eid, layout, immediate = false) {
    const pos = layout.getPosition(eid);
    if (!pos) return;

    if (immediate || this.mode === 'none') {
      this.renderer.viewport.x = pos.x;
      this.renderer.viewport.y = pos.y;
      return;
    }

    const target = { x: pos.x, y: pos.y, zoom: this._targetZoom() };
    return this._animate(target);
  }

  async flyToChain(chain, layout) {
    if (!chain || chain.length === 0) return;

    const eids = chain;
    if (this.mode === 'trace') {
      for (let i = 0; i < eids.length; i++) {
        const eid = eids[i];
        const pos = layout.getPosition(eid);
        if (!pos) continue;
        const target = { x: pos.x, y: pos.y, zoom: this._targetZoom() };
        const dur = i === 0 ? 500 : 400;
        await this._animate(target, dur, this.mode);
        if (this.cancelled) return;
        await this._delay(i < eids.length - 1 ? 200 : 0);
        if (this.cancelled) return;
      }
    } else {
      const lastEid = eids[eids.length - 1];
      const pos = layout.getPosition(lastEid);
      if (!pos) return;
      const target = { x: pos.x, y: pos.y, zoom: this._targetZoom() };
      await this._animate(target, this._duration(), this.mode);
    }
  }

  _targetZoom() {
    return Math.max(1.0, this.renderer.viewport.zoom);
  }

  _duration() {
    switch (this.mode) {
      case 'impulse': return 800;
      case 'tunnel': return 600;
      case 'trace': return 400;
      case 'orbital': return 1200;
      case 'warp': return 900;
      default: return 800;
    }
  }

  async _animate(target, duration, mode) {
    if (this.animating) {
      this.cancelled = true;
    }

    return new Promise((resolve) => {
      this.animating = true;
      this.cancelled = false;
      this.startViewport = {
        x: this.renderer.viewport.x,
        y: this.renderer.viewport.y,
        zoom: this.renderer.viewport.zoom,
      };
      this.endViewport = { ...target };
      this.startTime = performance.now();
      this.duration = duration || this._duration();
      this._mode = mode || this.mode;
      this._resolve = resolve;

      if (this._mode === 'warp') {
        this._warpPhase = 'out';
      }
    });
  }

  tick(now) {
    if (!this.animating) return;

    if (this.cancelled) {
      this.animating = false;
      if (this._resolve) this._resolve();
      return;
    }

    const elapsed = now - this.startTime;
    const t = Math.min(1, elapsed / this.duration);

    const mode = this._mode || this.mode;

    if (mode === 'warp') {
      this._tickWarp(t, now);
      return;
    }

    const eased = this._ease(t, mode);
    this.renderer.viewport.x = this.startViewport.x + (this.endViewport.x - this.startViewport.x) * eased;
    this.renderer.viewport.y = this.startViewport.y + (this.endViewport.y - this.startViewport.y) * eased;
    this.renderer.viewport.zoom = this.startViewport.zoom + (this.endViewport.zoom - this.startViewport.zoom) * eased;

    if (t >= 1) {
      this.animating = false;
      if (this._resolve) this._resolve();
    }
  }

  _tickWarp(t, now) {
    const halfDuration = this.duration / 2;
    const elapsed = now - this.startTime;

    if (this._warpPhase === 'out') {
      const tOut = Math.min(1, elapsed / halfDuration);
      const eased = this._easeOutCubic(tOut);
      const minZoom = 0.12;
      this.renderer.viewport.zoom = this.startViewport.zoom + (minZoom - this.startViewport.zoom) * eased;
      this.renderer.viewport.x = this.startViewport.x + (0 - this.startViewport.x) * eased * 0.3;
      this.renderer.viewport.y = this.startViewport.y + (0 - this.startViewport.y) * eased * 0.3;

      if (tOut >= 1) {
        this._warpPhase = 'pause';
        this._warpPauseStart = now;
      }
    } else if (this._warpPhase === 'pause') {
      if (now - this._warpPauseStart > 150) {
        this._warpPhase = 'in';
        this._warpInStart = now;
      }
    } else if (this._warpPhase === 'in') {
      const tIn = Math.min(1, (now - this._warpInStart) / (halfDuration * 0.75));
      const eased = this._easeInCubic(tIn);
      this.renderer.viewport.x = 0 + (this.endViewport.x - 0) * eased;
      this.renderer.viewport.y = 0 + (this.endViewport.y - 0) * eased;
      this.renderer.viewport.zoom = 0.12 + (this.endViewport.zoom - 0.12) * eased;

      if (tIn >= 1) {
        this.animating = false;
        if (this._resolve) this._resolve();
      }
    }
  }

  _ease(t, mode) {
    switch (mode) {
      case 'impulse':
        return this._easeOutCubic(t);
      case 'tunnel':
        return t < 0.5
          ? this._easeInCubic(t * 2) * 0.5
          : 0.5 + this._easeOutCubic((t - 0.5) * 2) * 0.5;
      case 'trace':
        return this._easeOutQuad(t);
      case 'orbital':
        return this._easeInOutSine(t);
      default:
        return this._easeOutCubic(t);
    }
  }

  _easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }
  _easeInCubic(t) { return t * t * t; }
  _easeOutQuad(t) { return 1 - (1 - t) * (1 - t); }
  _easeInOutSine(t) { return -(Math.cos(Math.PI * t) - 1) / 2; }

  _delay(ms) {
    if (ms <= 0) return Promise.resolve();
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  cancel() {
    this.cancelled = true;
    if (this._resolve) this._resolve();
    this.animating = false;
  }
}
