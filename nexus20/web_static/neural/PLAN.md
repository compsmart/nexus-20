# NEXUS Neural Navigator — Design Plan

Full-page, cyberpunk-styled HTML5/Canvas visualisation at `/neural` that renders the nexus-20 memory as an interactive neural network. Type-clustered force-directed layout, streaming viewport-culled rendering, animated query path propagation, on-demand neighborhood detail loading, full CRUD memory management, and ingest-from-text.

---

## 1. Streaming / Open-World Architecture

### 3-Tier Loading Model

| Tier | What | When | Payload |
|---|---|---|---|
| **Index** | `{eid, label, type, degree}` for all entities + schema | On page load (once) | ~20KB for 2000 entities |
| **Viewport culling** | Canvas only renders entities/edges within viewport + buffer | Every frame | No API calls — canvas clipping |
| **Detail-on-demand** | Full entity info + all connected facts + 1-hop neighbors | On entity click/select | ~2-5KB per entity |

The index is small enough to hold in memory (~500KB JS). Canvas culling handles rendering perf (~50-200 visible entities at typical zoom). Detail loads on interaction and is cached (LRU, max 50 entries).

### Performance Targets

- **2000 entities**: index loads in ~100ms
- **Rendering**: 60fps via viewport culling
- **Layout**: 300 iterations over 2000 nodes ~2s client-side, cached to localStorage
- **Memory**: index (~500KB) + viewport entities (~1KB each) + LRU cache (50 x ~5KB) = ~1MB total

---

## 2. Backend API Endpoints

### New Graph Endpoints

| Method | Endpoint | Returns |
|---|---|---|
| `GET` | `/api/graph/index` | `{entities: [{eid, label, type, degree}], relations: [{name, count}], schema: {edges, types}}` |
| `GET` | `/api/graph/neighborhood?eid=X` | `{entity: {full details}, facts: [{...}], neighbors: [{eid, label, type}]}` |
| `GET` | `/api/graph/schema` | `{types: [...], edges: [{subject_type, predicate, object_types}], predicates_by_type}` |
| `GET` | `/api/graph/search?q=X&limit=N` | `{entities: [{eid, label, type, degree, score}], facts: [{subject_eid, subject_label, relation, object_eid, object_label, score}]}` |

### New CRUD Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `DELETE` | `/api/entities/{eid}` | — | Delete entity + all connected facts, rebuild HRR store |
| `PATCH` | `/api/entities/{eid}` | `{canonical?, type?, aliases?}` | Update entity metadata |
| `DELETE` | `/api/facts` | `{subject_eid, relation, object_eid}` | Delete specific fact |
| `PATCH` | `/api/facts` | `{subject_eid, relation, object_eid, new_relation?, new_object?}` | Update fact |

### Route

| Method | Path | Serves |
|---|---|---|
| `GET` | `/neural` | `neural/navigator.html` |
| `GET` | `/neural/static/*` | Files from `neural/` directory |

---

## 3. Visual Design — Cyberpunk / Dark Neon

### Color Palette

| Token | Value | Usage |
|---|---|---|
| `--bg` | `#0a0e1a` | Canvas background |
| `--neon-blue` | `#00d4ff` | Primary glow, person entities |
| `--neon-green` | `#00ff88` | Direct fact hits, success states |
| `--neon-amber` | `#ffaa00` | Algebraic HRR hits, warnings |
| `--neon-purple` | `#bf5fff` | Schema types, special highlights |
| `--neon-red` | `#ff3366` | Destructive actions, errors |
| `--neon-white` | `#e0e8ff` | Default entity color, text |

### Neurons (Entities)

- Circle with radial gradient glow (`shadowBlur`)
- Size: `8 + log2(degree + 1) * 4` pixels (base 8, scales with connectivity)
- Color by type: person=cyan, company=green, city=amber, country=purple, other=white
- Labels rendered when zoom > 0.6 (avoid clutter at overview)
- Selected entity: pulsing ring animation

### Synapses (Facts/Edges)

- Curved bezier lines (slight arc to avoid overlap on bidirectional)
- Animated particles flowing subject → object (glowing dots)
- Direct (fact_index): bright green; Algebraic (HRR): amber
- Opacity fades with distance from viewport center

### Background

- Subtle animated dot grid (perspective, shifts with pan)
- Optional scan-line overlay for cyberpunk feel
- Type cluster labels when zoomed out

---

## 4. Layout — Type-Clustered Force-Directed

### Forces

| Force | Description |
|---|---|
| **Repulsion** | All nodes repel each other (Coulomb's law) |
| **Attraction** | Connected nodes attract (spring force along edges) |
| **Type clustering** | Virtual "type center" nodes attract same-type entities |
| **Type centers** | Arranged in a circle, spacing based on type count |
| **Centering** | Weak force pulling everything toward (0,0) |

### Implementation

- Barnes-Hut approximation for > 500 entities (O(n log n) repulsion)
- 300 iterations to settle, then freeze
- Cache positions to `localStorage` keyed by entity set hash
- Incremental updates: new entities positioned near type cluster center

---

## 5. Interaction Model

### Viewport Controls

| Input | Action |
|---|---|
| Mouse drag | Pan viewport |
| Scroll wheel | Zoom (smooth, centered on cursor) |
| Click neuron | Select entity, open detail panel |
| Double-click | Fly-to entity |
| Right-click | Context menu |
| `W/A/S/D` | Pan (keyboard) |
| `+/-` | Zoom in/out |
| `Escape` | Cancel animation / close panel |
| `Tab` | Cycle fly-to animation mode |
| `F` | Toggle auto-fly |
| `Ctrl+F` | Open search panel |
| `C` | Center on selected entity |

### Query Input

- Top-center query bar with neon border
- Enter to submit → `POST /api/query`
- Auto-fly toggle (`🎯`): when ON, fly to result neurons after query
- Query result rendered as floating card above query bar

---

## 6. Fly-to Animations — 5 Modes

### Animation 1: Neural Impulse (default)
Camera accelerates toward target, decelerates smoothly (ease-out cubic). Bright pulse wave at start, trail of fading afterimages. Duration: ~800ms. Best for single-hop, short distances.

### Animation 2: Quantum Tunnel
Current view pixelates/glitches apart. Brief blackout with path flash. Resolve into new position with ripple. Duration: ~600ms. Best for long-distance, cross-cluster jumps.

### Animation 3: Synapse Trace
Camera follows the query chain path hop-by-hop. Pauses at each intermediate node (200ms each). Each visited node pulses. Duration: ~400ms per hop. Best for multi-hop queries, understanding reasoning.

### Animation 4: Orbital Sweep
Camera swings in a wide arc (bezier curve through a midpoint). Slight parallax rotation. Duration: ~1200ms. Best for presentations, surveying the landscape.

### Animation 5: Zoom-Warp
Zoom out rapidly to show full graph (~300ms). Brief pause with both source + target highlighted. Zoom in rapidly to target (~400ms). "World map → street map" feel. Duration: ~900ms. Best for orienting user.

### Query Path Visualization During Animation

- Source entity: bright pulsing ring (cyan)
- Path edges: animated neon particle stream
- Intermediate hops: each flashes briefly
- Target entity: growing concentric rings (sonar effect), persist until dismissed
- Trail: fading "signal trace" line lingers 2s after animation

---

## 7. Search

### Search Panel (left side, collapsible)

- `Ctrl+F` or search icon to open
- Client-side fuzzy search over graph index (labels, types, EIDs, relation names)
- Server-side fallback: `GET /api/graph/search?q=X`
- Results grouped: Entities section + Facts section with count badges
- Click entity result → fly-to entity
- Click fact result → fly-to subject entity + highlight edge
- Arrow keys navigate, Enter selects
- Filter tabs: All / Entities / Facts

---

## 8. Edit & Delete (Memory Management)

### Context Menu (right-click)

- On Neuron: Edit Entity, Delete Entity, Probe, Add Fact
- On Synapse: Edit Fact, Delete Fact

### Edit Entity Modal
Fields: Label, Type, Aliases. Subject locked. Save calls `PATCH /api/entities/{eid}`.

### Edit Fact Modal
Fields: Relation (editable), Object (editable). Subject locked. Save calls `PATCH /api/facts`.

### Delete Confirmation
Toast notification: "Delete X and N connected facts?" with Cancel/Delete buttons.

### Post-Mutation Canvas Animations
- **New entity**: materialize — bright point → expand to full neuron with shockwave
- **Edited entity**: flash pulse (1x → 1.3x → 1x scale)
- **Deleted entity**: dissolve — shrink to point, edges retract, fade out
- **New fact**: edge draws itself from subject→object with tracing particle
- **Deleted fact**: particles reverse, edge dissolves

After any mutation: refresh graph index, update layout, invalidate neighborhood cache.

---

## 9. Quick Ingest (Create Memories from Text)

### Ingest Bar (bottom center, always visible)

- Chat-style text input
- Enter or click to preview → `POST /api/ingest/text/preview`
- Preview panel shows extracted triples with checkboxes
- Select/deselect individual triples
- "Ingest to Memory" commits checked → `POST /api/ingest/text`
- After ingest: canvas refreshes + new entities materialize

### Quick Add Entity (`+E` button)
Modal: Label, Type, Aliases. Calls `POST /api/entities`.

### Quick Add Fact (`+F` button)
Modal: Subject (entity dropdown), Relation (datalist + free text), Object (free text), "Object is entity" checkbox. Calls `POST /api/facts`.

---

## 10. Minimap

- Bottom-right corner, small canvas rendering all entities as dots
- Viewport rectangle overlay (draggable)
- Color-coded dots by type
- Click minimap to navigate

---

## 11. File Structure

```
nexus20/web_static/neural/
├── navigator.html    (~80 lines)   — Full-page canvas + HUD overlay skeleton
├── navigator.css     (~500 lines)   — Dark cyberpunk theme, HUD, panels, modals
├── navigator.js     (~500 lines)   — Main controller: canvas, viewport, input, animation loop
├── graph.js         (~350 lines)   — Data: index loading, search, mutations, caching
├── layout.js        (~400 lines)   — Force-directed type-clustered layout engine
├── renderer.js      (~700 lines)   — Canvas renderer: neurons, synapses, particles, viewport culling
├── hud.js           (~500 lines)   — Search panel, detail panel, modals, ingest bar, quick-add
├── animator.js      (~300 lines)   — 5 fly-to animation modes, viewport interpolation
└── mutations.js     (~250 lines)   — Edit/delete/create orchestration + canvas animations
```

---

## 12. Implementation Order

| Step | Files | Description |
|---|---|---|
| 1 | `web.py` | Add new API endpoints + `/neural` route |
| 2 | `neural/navigator.html` | Full-page canvas + HUD skeleton |
| 3 | `neural/navigator.css` | Dark cyberpunk theme |
| 4 | `neural/graph.js` | Data loading + caching |
| 5 | `neural/layout.js` | Force-directed layout |
| 6 | `neural/renderer.js` | Canvas rendering |
| 7 | `neural/animator.js` | Fly-to animations |
| 8 | `neural/mutations.js` | CRUD + canvas animations |
| 9 | `neural/hud.js` | Search, detail panel, modals, ingest |
| 10 | `neural/navigator.js` | Main loop, input, integration |
| 11 | `index.html` | Add Neural link in topbar |
