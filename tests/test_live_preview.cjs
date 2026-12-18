const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { createPreviewPlayer } = require("../src/live_preview/player.js");

function fixture() {
  const images = [], painted = [], cleared = [];
  class Image { constructor() { images.push(this); } }
  const context = { fillRect: () => cleared.push(true), drawImage: image => painted.push(image.src) };
  const canvas = { width: 960, height: 540, getContext: () => context };
  return { player: createPreviewPlayer(canvas, Image), images, painted, cleared };
}
const frame = (sequence, stream_id = "a") => ({ sequence, stream_id, jpeg: String(sequence) });

test("keeps previous picture while decoding and after a malformed frame", () => {
  const f = fixture();
  f.player.render(frame(1)); f.images[0].onload();
  const clears = f.cleared.length;
  f.player.render(frame(2));
  assert.equal(f.cleared.length, clears);
  assert.deepEqual(f.painted, ["data:image/jpeg;base64,1"]);
  f.images[1].onerror();
  assert.equal(f.painted.length, 1);
  f.player.render(frame(3)); f.images[2].onload();
  assert.equal(f.painted.at(-1), "data:image/jpeg;base64,3");
});

test("bounds pending work and decodes only the newest queued frame", () => {
  const f = fixture();
  for (let i = 1; i <= 100; i++) f.player.render(frame(i));
  assert.equal(f.images.length, 1);
  f.images[0].onload();
  assert.equal(f.images.length, 2);
  assert.equal(f.images[1].src, "data:image/jpeg;base64,100");
  f.images[1].onload();
  assert.equal(f.painted.length, 2);
  f.player.render(frame(100)); f.player.render(frame(99));
  assert.equal(f.images.length, 2);
});

test("late frames from a previous upload cannot overwrite the new upload", () => {
  const f = fixture();
  f.player.render(frame(20, "old")); f.player.render(frame(0, "new"));
  f.images[0].onload();
  assert.equal(f.painted.length, 0);
  f.images[1].onload();
  assert.deepEqual(f.painted, ["data:image/jpeg;base64,0"]);
  f.player.render(frame(1, "new")); f.images[2].onload();
  assert.equal(f.painted.at(-1), "data:image/jpeg;base64,1");
});

test("multiple upload changes retain only the last pending upload", () => {
  const f = fixture();
  f.player.render(frame(1, "a")); f.player.render(frame(0, "b")); f.player.render(frame(0, "c"));
  f.images[0].onerror();
  assert.equal(f.images.length, 2);
  f.images[1].onload();
  assert.equal(f.painted.length, 1);
  assert.equal(f.images.length, 2);
});

test("component handshakes, reserves a fixed height and accepts only parent render events", () => {
  const html = fs.readFileSync(path.join(__dirname, "../src/live_preview/index.html"), "utf8");
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const messages = [], renders = [];
  const parent = { postMessage: message => messages.push(message) };
  let receive, resize;
  vm.runInNewContext(script, {
    window: { parent, addEventListener: (_, callback) => { receive = callback; } },
    document: { getElementById: () => ({}), querySelector: () => ({ getBoundingClientRect: () => ({ height: 337.5 }) }) },
    TrafficPreview: { createPreviewPlayer: () => ({ render: args => renders.push(args) }) },
    Image: class {},
    ResizeObserver: class { constructor(callback) { resize = callback; } observe() {} }
  });
  assert.equal(messages[0].type, "streamlit:componentReady");
  assert.equal(messages[0].apiVersion, 1);
  assert.equal(messages[1].height, 338);
  resize();
  assert.equal(messages.length, 2);
  receive({ source: {}, data: { type: "streamlit:render", args: frame(1) } });
  assert.equal(renders.length, 0);
  receive({ source: parent, data: { type: "streamlit:render", args: frame(1) } });
  assert.equal(renders.length, 1);
});
