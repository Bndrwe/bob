// node bench/live_startup.mjs — exercise the viewer with a mock WebGL2 context.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {Script} from 'node:vm';
import {gzipSync} from 'node:zlib';

const html = readFileSync(new URL('../tools/live/bob-live.html', import.meta.url), 'utf8');
const viewer = new Script(html.split('<script>')[1].split('</script>')[0], {filename: 'bob-live.html'});
const json = new TextEncoder().encode('{"asset":{"version":"2.0"}} ');
const model = new ArrayBuffer(20 + json.length);
new Uint32Array(model, 0, 5).set([0x46546c67, 2, model.byteLength, json.length, 0x4e4f534a]);
new Uint8Array(model, 20).set(json);
const noop = () => {};

function page({parallel = true, broken = false, offline = false, renderer = ''} = {}) {
  const queue = [], programs = [], errors = [], deleted = new Set(), canvas = new EventTarget();
  let checks = 0, shaders = 0, lost = false, now = 0, connections = 0, flushes = 0;
  const gl = new Proxy({
    LINK_STATUS: 1, ACTIVE_UNIFORMS: 2, isContextLost: () => lost,
    getExtension(name) {
      if (renderer && name === 'WEBGL_debug_renderer_info') return {UNMASKED_RENDERER_WEBGL: 4};
      return parallel && name === 'KHR_parallel_shader_compile' ? {COMPLETION_STATUS_KHR: 3} : null;
    },
    getParameter(key) { assert.equal(key, 4); return renderer; },
    flush() { flushes++; },
    createShader: () => ({}), compileShader() { shaders++; }, deleteShader: s => deleted.add(s),
    createProgram: () => ({shaders: []}), attachShader: (p, s) => p.shaders.push(s), linkProgram: p => programs.push(p),
    getShaderParameter() { assert.fail('synchronous compile query'); },
    getProgramParameter(p, key) {
      assert(!lost);
      if (key === 3) return p.ready;
      checks++;
      if (key === 1) return !broken;
      assert.equal(key, 2); return 1;
    },
    getActiveUniform: () => ({name: 'example[0]', type: 42}), getUniformLocation: () => 7,
    getAttachedShaders: p => p.shaders, getShaderInfoLog: () => 'shader log', getProgramInfoLog: () => 'link log',
    useProgram(p) { assert.equal(p.u.example[0], 7); assert(!p.stale); },
  }, {get: (o, k) => o[k] ?? noop});
  canvas.getContext = () => {
    assert.equal(connections, offline ? 0 : 1);
    assert.deepEqual([canvas.width, canvas.height], [640, 480]);
    return gl;
  };
  canvas.clientWidth = 640; canvas.clientHeight = 480;
  const saved = offline ? {textContent: JSON.stringify({state: {name: 'empty'}, model: gzipSync(new Uint8Array(model)).toString('base64')})} : null;
  const elements = {view: canvas, parts: {hidden: true}};
  const ctx = {
    document: {getElementById: id => id === 'saved' ? saved : (elements[id] ??= {}), createElement: () => ({}), addEventListener: noop,
      querySelector: () => ({replaceChildren: noop})},
    EventSource: class { constructor() { assert(!offline); connections++; } }, ResizeObserver: class { observe() {} },
    Response, Blob, DecompressionStream, atob,
    URLSearchParams, location: {search: ''}, TextDecoder, devicePixelRatio: 1, console: {error: (...args) => errors.push(args.join(' '))},
    matchMedia: () => new EventTarget(), addEventListener: noop, setInterval: noop,
    performance: {now: () => now}, getComputedStyle: () => ({getPropertyValue: () => '#ffffff'}),
    requestAnimationFrame: f => queue.push(f),
  };
  ctx.window = ctx; viewer.runInNewContext(ctx);
  const opened = offline && new Promise((resolve, reject) => {
    const show = ctx.show, log = ctx.console.error;
    ctx.console.error = (...args) => { log(...args); reject(args[0]); };
    ctx.show = (...args) => { show(...args); resolve(); };
  });
  assert.equal(shaders, 6); assert.equal(deleted.size, 6); assert.equal(programs.length, 4);
  assert.equal(programs[0].shaders[0], programs[1].shaders[0]);
  assert.equal(programs[0].shaders[0], programs[2].shaders[0]);
  assert.equal(checks, 0);
  return {
    show: rev => ctx.show(model, rev), tick(ms = 16) { assert.equal(queue.length, 1); queue.shift()(now += ms); },
    ready() { programs.forEach(p => p.ready = true); },
    lose() {
      lost = true; programs.forEach(p => p.stale = true);
      assert(!canvas.dispatchEvent(new Event('webglcontextlost', {cancelable: true})));
    },
    restore(device = renderer) { renderer = device; lost = false; canvas.dispatchEvent(new Event('webglcontextrestored')); },
    canvas, get flushes() { return flushes; },
    get checks() { return checks; }, live: ctx.bobLive, programs, errors, queue, opened,
  };
}

const online = page();
online.tick(); assert.equal(online.queue.length, 0); // no polling while waiting for a model
online.show(1); online.tick(); assert.equal(online.checks, 0); assert.equal(online.live.frames, 0);
online.show(2); online.ready(); online.tick(); assert.equal(online.live.rev, 2); assert.equal(online.live.frames, 1);
const checks = online.checks;
online.live.draw(); online.tick(); assert.equal(online.checks, checks);
assert.equal(online.flushes, 1); // only the initial link batch without renderer info
online.lose(); online.show(3); online.tick(); online.restore(); online.tick();
assert.equal(online.programs.length, 8); assert.equal(online.checks, checks);
online.ready(); online.tick(); assert.equal(online.live.frames, 3); assert.deepEqual(online.errors, []);

const software = page({renderer: 'ANGLE (Google, SwiftShader Device)'});
software.show(1); software.ready(); software.tick();
assert.equal(software.flushes, 2); // one link batch and one rendered frame
// A width-only resize must not reset the height, even to its existing value.
Object.defineProperty(software.canvas, 'height', {value: 480, writable: false});
software.canvas.clientWidth = 432;
software.live.draw(); software.tick();
assert.equal(software.canvas.width, 432); assert.equal(software.flushes, 3);
software.lose(); software.restore('ANGLE (Intel, D3D11)'); software.ready(); software.tick();
assert.equal(software.live.frames, 3); assert.equal(software.flushes, 4); // only the new link batch

const fallback = page({parallel: false});
fallback.show(1); fallback.tick(); assert.equal(fallback.live.frames, 1);
const stalled = page();
stalled.show(1); stalled.tick(); stalled.lose(); stalled.tick(); stalled.restore(); stalled.tick(5000);
assert.equal(stalled.live.frames, 1); assert.equal(stalled.programs[0].u, undefined);
const broken = page({broken: true});
broken.show(1); broken.ready(); broken.tick();
assert.match(broken.errors[0], /shader log.*link log/s);
assert.equal(broken.live.frames, 0); assert.equal(broken.queue.length, 0);
const offline = page({offline: true});
await offline.opened; offline.ready(); offline.tick();
assert.equal(offline.live.frames, 1); assert.deepEqual(offline.errors, []);
console.log('PASS live and offline startup, shared shaders, replacement, fallback, context recovery and link errors');
