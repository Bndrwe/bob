// node bench/live_gpu.mjs. Exercise the viewer with in-memory GLBs and a
// recording WebGL interface. No browser, network, GPU or Bob executable.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {runInNewContext} from 'node:vm';

const html = readFileSync(new URL('../tools/live/bob-live.html', import.meta.url), 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];

// A coat with two distinct, opaque fur materials and an independent triangle.
function fixture({tip = 3, red = .5, shift = 0, reverse = false, shared = false, uv, animated = false} = {}) {
  const views = [], accessors = [], chunks = [];
  let length = 0;
  function add(data, type) {
    const pad = (-data.byteLength) & 3;
    chunks.push(Buffer.from(data.buffer), Buffer.alloc(pad));
    views.push({buffer: 0, byteOffset: length, byteLength: data.byteLength});
    length += data.byteLength + pad;
    return accessors.push({type, bufferView: views.length - 1, count: 3,
      componentType: data instanceof Uint16Array ? 5123 : 5126}) - 1;
  }
  function triangle(x, material) {
    const POSITION = add(new Float32Array([x, 0, 0, x + 1, 0, 0, x, 1, 0]), 'VEC3');
    const NORMAL = add(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 'VEC3');
    return {attributes: {POSITION, NORMAL}, indices: add(new Uint16Array([0, 1, 2]), 'SCALAR'), material};
  }
  const meshes = [{primitives: [triangle(0, 0), triangle(1, 1), triangle(2, 2)]}, {primitives: [triangle(tip, 0)]}];
  const materials = ['coat', 'coat.fur1', 'coat.fur2'].map((name, i) => ({name,
    pbrMetallicRoughness: {baseColorFactor: [i === 1 ? red : 0, i / 3, .5, 1], roughnessFactor: .3}}));
  const nodes = [{name: 'coat', mesh: 0, translation: [shift, 0, 0]}, {name: 'other', mesh: 1}];
  if (reverse) nodes.reverse();
  if (shared) nodes.push({name: 'copy', mesh: 1});
  const doc = {asset: {version: '2.0'}, meshes, materials, nodes, accessors, bufferViews: views,
    buffers: [{byteLength: length}], scene: 0, scenes: [{nodes: nodes.map((_, i) => i)}]};
  if (uv !== undefined) {
    meshes[1].primitives[0].attributes.TEXCOORD_0 = add(new Float32Array([0, 0, uv, 0, 0, 1]), 'VEC2');
    materials[0].pbrMetallicRoughness.baseColorTexture = {index: 0};
    doc.textures = [{source: 0}]; doc.images = [{bufferView: 0, mimeType: 'image/png'}]; // mock decoder
  }
  if (animated) {
    const input = add(new Float32Array([0, 1, 2]), 'SCALAR');
    const output = add(new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 0]), 'VEC3');
    doc.animations = [{channels: [{sampler: 0, target: {node: 1, path: 'translation'}}], samplers: [{input, output}]}];
  }
  doc.buffers[0].byteLength = length;
  let json = JSON.stringify(doc); json += ' '.repeat(-json.length & 3);
  const words = (...values) => Buffer.from(new Uint32Array(values).buffer);
  const head = words(0x46546c67, 2, 28 + json.length + length, json.length, 0x4e4f534a);
  return Uint8Array.from(Buffer.concat([head, Buffer.from(json), words(length, 0x004e4942), ...chunks])).buffer;
}

const live = new Set(), textures = new Set(), events = {}, noop = () => {};
let bound, stats, fail, now = 0, timer, decoded = 0;
const reset = () => { stats = {geometry: 0, dynamic: 0, cube: 0, vaos: 0}; };
const create = () => { const handle = {}; live.add(handle); return handle; };
const release = h => assert(live.delete(h), 'stale handle or double release');
const gl = new Proxy({
  createProgram: () => ({}), getShaderParameter: () => true, getExtension: () => null,
  getProgramParameter: (p, k) => k === gl.LINK_STATUS,
  createTexture() { const t = {}; textures.add(t); return t; },
  deleteTexture(t) { assert(textures.delete(t)); },
  createBuffer: create, deleteBuffer: release, deleteVertexArray: release,
  createVertexArray() { if (fail === 'vao') throw Error('injected'); stats.vaos++; return create(); },
  bindVertexArray(v) { assert(!v || live.has(v)); bound = v; },
  bindBuffer(target, b) {
    assert(live.has(b));
    if (target === gl.ELEMENT_ARRAY_BUFFER && bound) bound.index = b;
  },
  bufferData(target, data, usage) { stats[usage === gl.DYNAMIC_DRAW ? 'dynamic' : 'geometry']++; },
  texImage2D(target, ...args) {
    if (target === gl.TEXTURE_2D) { if (args.length === 5) decoded++; return; }
    if (fail === 'sky') throw Error('injected'); stats.cube++;
  },
  drawElementsInstanced() { assert(live.has(bound.index)); }
}, {get: (o, k) => o[k] ?? (/^[A-Z_0-9]+$/.test(k) ? k : noop)});
const canvas = {clientWidth: 1920, clientHeight: 1080, getContext: () => gl, setPointerCapture: noop,
  addEventListener: (name, fn) => { events[name] = fn; }};
const el = () => ({hidden: true, append: noop, setAttribute: noop, replaceChildren: noop});
const elements = {}, page = {
  Blob, Option: class {}, createImageBitmap: async () => ({}),
  document: {addEventListener: noop, getElementById: id => id === 'saved' ? null : id === 'view' ? canvas : (elements[id] ??= el()), createElement: el},
  URLSearchParams, location: {search: ''}, TextDecoder, performance: {now: () => now},
  requestAnimationFrame: noop, setInterval: noop, setTimeout: f => (timer = f), clearTimeout: noop,
  EventSource: class {}, ResizeObserver: class { observe() {} }, addEventListener: noop,
  getComputedStyle: () => ({getPropertyValue: () => '#ffffff'}), devicePixelRatio: 1,
  matchMedia: () => ({matches: true, addEventListener: noop})
};
reset(); page.window = page;
runInNewContext(script, page);
const view = page.bobLive;
const colors = [], set = page.set;
page.set = (p, u) => { if (u.base) colors.push(u.base[0]); set(p, u); };
const apply = opts => {
  reset();
  page.show(fixture(opts), view.rev + 1);
  page.instances(view.scene);
  return view.scene.batches;
};
const initial = apply();
assert.deepEqual(stats, {geometry: 12, dynamic: 4, cube: 36, vaos: 4});
const [coat, first, second] = initial;
page.frame(now += 16); colors.length = 0; // Finish linking the shader programs.
for (const b of initial) page.drawBatch({u: {}}, b, true);
for (const b of initial) assert.equal(b.tri.index, b.index, 'wire setup cannot change a triangle VAO');
assert.equal(page.cast(view.scene, [.2, .2, 1], [0, 0, -1]).n.name, 'coat');
const [other, next, fur1, fur2] = apply({tip: 4, reverse: true});
assert.deepEqual(stats, {geometry: 3, dynamic: 1, cube: 0, vaos: 1});
assert.equal(next.tri, coat.tri);
assert.equal(next.edges, coat.edges);
assert.equal(fur1.tri, first.tri);
assert.equal(fur2.tri, second.tri);
assert(!live.has(initial[3].edges));
assert.equal(view.fresh.join(), 'other');
const recolored = apply({tip: 4, red: .8});
assert.equal(stats.geometry + stats.vaos, 0);
assert.equal(recolored[1].p.mat.u.base[0], .8);
assert.notDeepEqual(recolored[1].p.mat.u.base, recolored[2].p.mat.u.base);
assert.equal(view.fresh.join(), 'coat');
assert.equal(recolored[3].tri, other.tri);
page.frame(now += 16);
assert.deepEqual(colors, [0, .8, 0, 0], 'each coat primitive draws with its own uniform color');

const current = view.scene, count = live.size, before = new Set(textures);
fail = 'vao';
assert.throws(() => apply({tip: 6}), /injected/);
fail = 'sky';
assert.throws(() => page.upload(page.build(fixture(), {world: {color: [.2, .3, .4]}}), current), /injected/);
fail = false;
assert.deepEqual(textures, before);
assert.equal(view.scene, current);
assert.equal(live.size, count);
reset();
page.select(current.parts[0]); page.instances(current); assert.equal(stats.dynamic, 3);
current.parts[0].show = false; page.instances(current); assert.equal(recolored[0].n, 0);
const moved = apply({tip: 4, shift: 3});
assert.equal(moved[0].n, 0);
assert.equal(stats.geometry, 0);
view.scene.parts[0].show = true; page.instances(view.scene);
assert.equal(moved[0].lastInstance[3], 3);
assert.equal(moved[0].lastInstance[13], 1);
assert.equal(apply({shared: true})[3].n, 2);
assert.equal(stats.geometry, 3);
const repeated = apply();
for (let i = 0, n = live.size; i < 8; i++) { apply({tip: 4 + i}); assert.equal(live.size, n); }
assert.equal(view.scene.batches[0].tri, repeated[0].tri);
live.clear(); textures.clear(); bound = null; reset();
events.webglcontextrestored();
page.instances(view.scene);
assert.deepEqual(stats, {geometry: 12, dynamic: 4, cube: 36, vaos: 4});
assert(!view.scene.batches[0].edges);
page.frame(now += 16);
page.drawBatch({u: {}}, view.scene.batches[0], true);
assert.notEqual(view.scene.batches[0].edges, coat.edges);

// A UV-only change must invalidate the VAO. Keep textures independent even
// when all geometry is retained, and ignore late image decodes after a swap.
const mapped = apply({uv: .5})[3];
assert.equal(stats.geometry, 4);
const revised = apply({uv: .75})[3];
assert.equal(stats.geometry, 4);
assert(!live.has(mapped.attrs[2]));
const identical = apply({uv: .75})[3];
assert.equal(stats.geometry, 0);
assert.equal(identical.tri, revised.tri);
assert.notEqual(identical.maps[0], revised.maps[0]);
assert(!textures.has(revised.maps[0]));
await Promise.resolve();
assert.equal(decoded, 1);
apply();
assert.equal(stats.geometry, 3);
assert(!textures.has(identical.maps[0]));
apply({animated: true});
assert.equal(stats.geometry, 12);
apply();
assert.equal(stats.geometry, 12);

// Real input handlers and frame sizing with deterministic animation timestamps.
function drag(n, ms) {
  events.pointerdown({pointerId: 1, button: 0, clientX: 0, clientY: 0});
  for (let i = 0; i < n; i++) {
    now += ms;
    events.pointermove({pointerId: 1, buttons: 1, clientX: 10 + i, clientY: 0});
    page.frame(now);
  }
}
drag(15, 1000 / 60);
assert.equal(canvas.width, 1920);
drag(15, 1000 / 19);
assert.equal(canvas.width, 840);
elements.wire.onclick(); page.frame(now += 16);
assert.equal(canvas.width, 1920);
elements.wire.onclick(); page.frame(now += 16);
assert.equal(canvas.width, 840);
events.pointercancel({pointerId: 1});
page.frame(now += 16);
assert.equal(canvas.width, 1920);
events.wheel({preventDefault: noop, deltaY: 1}); page.frame(now += 16);
assert.equal(canvas.width, 840);
timer(); page.frame(now += 170);
assert.equal(canvas.width, 1920);
page.devicePixelRatio = 2;
drag(2, 16);
assert.equal(canvas.width, 3840);
drag(20, 50);
assert.equal(canvas.width, 840);
events.pointerup({pointerId: 1}); page.frame(now += 16);
assert.equal(canvas.width, 3840);
page.free(view.scene);
assert.equal(live.size, 0);
console.log('PASS live GPU reuse, rollback, picking, wireframes, context restoration and motion resolution');
