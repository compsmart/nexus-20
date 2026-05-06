class ForceLayout {
  constructor() {
    this.positions = new Map();
    this.velocities = new Map();
    this.typeCenters = new Map();
    this.iteration = 0;
    this.maxIterations = 350;
    this.alpha = 1.0;
    this.alphaDecay = 0.004;
    this.alphaMin = 0.001;
    this.settled = false;
  }

  initialize(entities, facts, schema) {
    this.positions.clear();
    this.velocities.clear();
    this.typeCenters.clear();
    this.settled = false;
    this.iteration = 0;
    this.alpha = 1.0;

    const types = [...new Set([...entities.values()].map(e => e.type).filter(Boolean))];
    const typeRadius = Math.max(300, types.length * 120);
    types.forEach((type, i) => {
      const angle = (2 * Math.PI * i) / types.length - Math.PI / 2;
      this.typeCenters.set(type, {
        x: Math.cos(angle) * typeRadius,
        y: Math.sin(angle) * typeRadius,
      });
    });

    const cacheKey = this._cacheKey(entities);
    const cached = this._loadCache(cacheKey);
    if (cached) {
      for (const [eid, pos] of cached) {
        this.positions.set(eid, pos);
        this.velocities.set(eid, { x: 0, y: 0 });
      }
      this.settled = true;
      return;
    }

    for (const [eid, e] of entities) {
      const tc = this.typeCenters.get(e.type) || { x: 0, y: 0 };
      this.positions.set(eid, {
        x: tc.x + (Math.random() - 0.5) * 200,
        y: tc.y + (Math.random() - 0.5) * 200,
      });
      this.velocities.set(eid, { x: 0, y: 0 });
    }

    this._runIterations(entities, facts, 300);
    this._saveCache(cacheKey);
  }

  _runIterations(entities, facts, count) {
    for (let i = 0; i < count; i++) {
      if (this.alpha < this.alphaMin) {
        this.settled = true;
        return;
      }
      this._step(entities, facts);
    }
  }

  _step(entities, facts) {
    this.iteration++;
    this.alpha *= (1 - this.alphaDecay);

    const positions = this.positions;
    const velocities = this.velocities;
    const n = entities.size;

    const repulsionStrength = 800;
    const attractionStrength = 0.005;
    const typeClusterStrength = 0.08;
    const centerStrength = 0.001;
    const damping = 0.85;

    for (const [eidA, posA] of positions) {
      let fx = 0, fy = 0;

      for (const [eidB, posB] of positions) {
        if (eidA === eidB) continue;
        let dx = posA.x - posB.x;
        let dy = posA.y - posB.y;
        let dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 1) dist = 1;
        const force = repulsionStrength / (dist * dist);
        fx += (dx / dist) * force;
        fy += (dy / dist) * force;
      }

      const eA = entities.get(eidA);
      if (eA) {
        const tc = this.typeCenters.get(eA.type);
        if (tc) {
          fx += (tc.x - posA.x) * typeClusterStrength;
          fy += (tc.y - posA.y) * typeClusterStrength;
        }
      }

      fx -= posA.x * centerStrength;
      fy -= posA.y * centerStrength;

      const vel = velocities.get(eidA) || { x: 0, y: 0 };
      vel.x = (vel.x + fx * this.alpha) * damping;
      vel.y = (vel.y + fy * this.alpha) * damping;
      velocities.set(eidA, vel);
    }

    for (const f of facts) {
      const posS = positions.get(f.subject_eid);
      const posO = positions.get(f.object_eid);
      if (!posS || !posO) continue;

      let dx = posO.x - posS.x;
      let dy = posO.y - posS.y;
      let dist = Math.sqrt(dx * dx + dy * dy);
      if (dist < 1) dist = 1;
      const idealDist = 120;
      const force = (dist - idealDist) * attractionStrength * this.alpha;

      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;

      const velS = velocities.get(f.subject_eid);
      const velO = velocities.get(f.object_eid);
      if (velS) { velS.x += fx; velS.y += fy; }
      if (velO) { velO.x -= fx; velO.y -= fy; }
    }

    for (const [eid, pos] of positions) {
      const vel = velocities.get(eid);
      if (!vel) continue;
      pos.x += vel.x;
      pos.y += vel.y;
    }
  }

  getPosition(eid) {
    return this.positions.get(eid);
  }

  getAllPositions() {
    return this.positions;
  }

  setPosition(eid, x, y) {
    this.positions.set(eid, { x, y });
    this.velocities.set(eid, { x: 0, y: 0 });
  }

  addEntity(eid, entity) {
    const tc = this.typeCenters.get(entity.type) || { x: 0, y: 0 };
    this.positions.set(eid, {
      x: tc.x + (Math.random() - 0.5) * 100,
      y: tc.y + (Math.random() - 0.5) * 100,
    });
    this.velocities.set(eid, { x: 0, y: 0 });
    this.settled = false;
    this.alpha = 0.3;
  }

  removeEntity(eid) {
    this.positions.delete(eid);
    this.velocities.delete(eid);
  }

  getTypeCenter(type) {
    return this.typeCenters.get(type);
  }

  getBounds() {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const [, pos] of this.positions) {
      if (pos.x < minX) minX = pos.x;
      if (pos.y < minY) minY = pos.y;
      if (pos.x > maxX) maxX = pos.x;
      if (pos.y > maxY) maxY = pos.y;
    }
    return { minX, minY, maxX, maxY };
  }

  _cacheKey(entities) {
    const eids = [...entities.keys()].sort();
    return `nexus-layout-${eids.join('-').slice(0, 80)}-${eids.length}`;
  }

  _loadCache(key) {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return null;
      return new Map(JSON.parse(raw));
    } catch {
      return null;
    }
  }

  _saveCache(key) {
    try {
      const data = [...this.positions];
      localStorage.setItem(key, JSON.stringify(data));
      const keys = Object.keys(localStorage).filter(k => k.startsWith('nexus-layout-'));
      if (keys.length > 3) {
        keys.sort();
        for (let i = 0; i < keys.length - 2; i++) {
          localStorage.removeItem(keys[i]);
        }
      }
    } catch {}
  }

  reheat() {
    this.alpha = 0.5;
    this.settled = false;
  }
}
