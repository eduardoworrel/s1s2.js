// Image System 2 (spec/MULTIMODAL.md section 10.11): decide({ keepState }) keeps each question's cache, session.generate() writes the decided letter,
// a new user turn and decodes greedily with the tied LM head. Fake text graph: hidden rows are scripted one-hot vectors, the embedding table is the identity,
// so the head's arg max is the scripted token. Checked: the first continuation row is the decided letter's, positions and mask continue the question's,
// the kept cache is the branch's present, the state is not consumed, the stop token ends the text, the decision is unchanged.
import { test } from "node:test";
import assert from "node:assert/strict";
import { ImageModel, headArgmax } from "../dist/media.js";

const H = 16, V = 16, LETTERS = [7, 8], IM_START = 2, IM_END = 3, VS = 4, VE = 5, PAD = 6;
const SPECIAL = { "<|im_start|>": IM_START, "<|im_end|>": IM_END, "<|vision_start|>": VS, "<|vision_end|>": VE, "<|image_pad|>": PAD };
const tok = {
  encode: (s) => s.split(/(<\|[a-z_]+\|>)/).filter(Boolean).flatMap((p) => (p in SPECIAL ? [SPECIAL[p]] : [...p].map(() => 1))),
  decode: (ids, o = {}) => ids.filter((i) => !(o.skipSpecial && i >= 2 && i <= 6)).map((i) => `t${i}`).join(""),
};
const ONE = 0x3c00;   // float16 1.0
const identity = new Uint16Array(V * H).map((_, i) => (i % H === Math.floor(i / H) ? ONE : 0));
const table = { hidden: H, rows: async (ids) => { const o = new Uint16Array(ids.length * H); ids.forEach((id, k) => (o[k * H + id] = ONE)); return o; } };
const oneHot = (i) => { const f = new Float32Array(H); f[i] = 1; return f; };

class T { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } }
const SPEC = {
  preprocess: { kind: "qwen-vl-patches", patchSize: 16, mergeSize: 2, temporalPatchSize: 2, mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5], resample: "pillow-bicubic", minPixels: 1024, maxPixels: 1024 },
  vision: { inputs: { pixelValues: "pv", grid: "grid" }, outputs: { features: "f", deepstack: ["d0"] }, devices: ["cpu"] },
  text: { inputs: { embeds: "e", attentionMask: "m", positionIds: "p", deepstack: ["d0"] }, cache: { pastKey: "pk.%d", pastValue: "pv.%d", presentKey: "k.%d", presentValue: "v.%d" },
    output: { hidden: "h" }, model: { layers: 1, kvHeads: 1, headDim: 2, hidden: H, vocab: V }, ioDtype: "float32", devices: ["cpu"] },
  prompt: { imagePad: PAD, visionStart: VS, visionEnd: VE, imStart: IM_START, imEnd: IM_END },
  readout: { kind: "option-letters", tokenIds: LETTERS, minOptions: 2, maxOptions: 2, temperature: 1 },
};

function fakeModel() {
  const calls = [];
  const text = {
    script: [],   // last-row token of each run, in order
    async run(feeds, fetches) {
      const n = feeds.e.dims[1], next = this.script.shift();
      if (next === undefined) throw new Error("fake text graph: script exhausted");
      calls.push({ feeds, fetches, n, id: calls.length });
      const h = new Float32Array(n * H); h.set(oneHot(next), (n - 1) * H);
      const out = { h: new T("float32", h, [1, n, H]) };
      for (const f of fetches) if (f !== "h") out[f] = new T("float32", new Float32Array(0), [1, 1, 0, 2]), out[f].from = calls.length - 1;
      return out;
    },
  };
  const vision = { async run() { return { f: new T("float32", new Float32Array(H), [1, H]), d0: new T("float32", new Float32Array(H), [1, H]) }; } };
  const rows = new Float32Array([...oneHot(LETTERS[0]), ...oneHot(LETTERS[1])]);
  const m = new ImageModel(SPEC, { Tensor: T }, vision, text, table, tok, rows, "cpu", false, null, undefined, async () => identity);
  return { m, text, calls };
}
const IMAGE = { rgb: new Uint8Array(32 * 32 * 3).fill(128), width: 32, height: 32 };
const REQ = { image: IMAGE, questions: [{ name: "shape", instruction: "Which shape?", options: ["circle", "square"] }] };

test("headArgmax is the arg max of hidden . row over a float16 table", () => {
  const h = new Float32Array(H).map((_, i) => Math.sin(i));
  const best = [...Array(V).keys()].reduce((b, v) => (h[v] > h[b] ? v : b), 0);
  assert.deepEqual(headArgmax(h, identity, H).id, best);
});

test("generate continues from the question's kept state: decided letter, new user turn, greedy until <|im_end|>", async () => {
  const { m, text, calls } = fakeModel();
  text.script = [0, LETTERS[1]];   // prefix, branch -> letter B
  const d = await m.decide(REQ, { keepState: true });
  assert.equal(d.answers[0].decision, "square");
  assert.ok(d.session);
  const branch = calls[1];
  assert.ok(branch.fetches.includes("k.0") && branch.fetches.includes("v.0"), "branch keeps its cache");
  const S = calls[0].n, L = branch.n, base0 = Number(branch.feeds.p.data[0]);

  text.script = [9, 10, IM_END];
  const g = await d.session.generate("Explain.", { maxNewTokens: 8 });
  assert.equal(g.text, "t9t10"); assert.equal(g.tokens, 2); assert.equal(g.finishReason, "stop"); assert.equal(g.sharedPrefill, true);
  assert.equal(g.answer, `t${LETTERS[1]}`);
  const cont = calls[2];
  assert.equal(cont.feeds.e.data[LETTERS[1]], 1, "first continuation row is the decided letter's embedding");
  assert.equal(cont.feeds["pk.0"].from, 1, "past = the branch's present");
  assert.equal(cont.feeds.m.dims[1], S + L + cont.n, "mask covers prefix + question + continuation");
  assert.deepEqual([...cont.feeds.p.data].slice(0, cont.n).map(Number), [...Array(cont.n).keys()].map((k) => base0 + L + k), "positions continue the question's");
  assert.deepEqual(cont.feeds.p.dims, [3, 1, cont.n]);
  assert.ok(cont.feeds.d0.data.every((x) => x === 0), "no DeepStack rows on text");
  const step = calls[3];
  assert.equal(step.n, 1); assert.equal(step.feeds["pk.0"].from, 2); assert.equal(Number(step.feeds.p.data[0]), base0 + L + cont.n);
  assert.equal(step.feeds.m.dims[1], S + L + cont.n + 1);

  // the kept state is not consumed: a second generate starts from the same cache; maxNewTokens cuts it
  text.script = [11, 12];
  const g2 = await d.session.generate("Explain.", { maxNewTokens: 1 });
  assert.equal(g2.text, "t11"); assert.equal(g2.finishReason, "length");
  assert.equal(calls[5].feeds["pk.0"].from, 1);
  assert.equal(d.answers[0].choice, 1, "the decision is unchanged");

  const r = await d.session.readoutToken();
  assert.deepEqual(r, { id: LETTERS[1], text: `t${LETTERS[1]}`, isDecidedLetter: true });
  d.session.dispose();
  await assert.rejects(() => d.session.generate("x"), /disposed/);
});

test("decide without keepState has no session and fetches no cache from the branches", async () => {
  const { m, text, calls } = fakeModel();
  text.script = [0, LETTERS[0]];
  const d = await m.decide(REQ);
  assert.equal(d.session, undefined);
  assert.deepEqual(calls[1].fetches, ["h"]);
  assert.equal(d.answers[0].decision, "circle");
});

test("generate honours an aborted signal; a stop token first gives empty text", async () => {
  const { m, text } = fakeModel();
  text.script = [0, LETTERS[0]];
  const d = await m.decide(REQ, { keepState: true });
  const ac = new AbortController(); ac.abort();
  await assert.rejects(() => d.session.generate("x", { signal: ac.signal }), { name: "AbortError" });
  text.script = [IM_END];
  const g = await d.session.generate("x");
  assert.equal(g.text, ""); assert.equal(g.tokens, 0); assert.equal(g.finishReason, "stop");
});

test("the ONNX head graph scores the vocabulary like the JavaScript loop", async (t) => {
  let ort;
  try { ort = await import("onnxruntime-node"); } catch { t.skip("onnxruntime-node is not installed"); return; }
  const { headGraphBytes } = await import("../dist/media.js");
  const V = 257, Hd = 36;
  let seed = 7; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) - 0.5;
  const f16 = (x) => { const b = new Float32Array([x]), i = new Uint32Array(b.buffer)[0]; const s = (i >>> 16) & 0x8000, e = ((i >>> 23) & 0xff) - 127 + 15, m = (i >>> 13) & 0x3ff; return e <= 0 ? s : e >= 31 ? s | 0x7c00 : s | (e << 10) | m; };
  const table = Uint16Array.from({ length: V * Hd }, () => f16(rnd()));
  const session = await ort.InferenceSession.create(headGraphBytes(table, V, Hd), { executionProviders: ["cpu"], logSeverityLevel: 3 });
  for (let k = 0; k < 8; k++) {
    const h = Float32Array.from({ length: Hd }, () => rnd() * 4);
    const { logits } = await session.run({ hidden: new ort.Tensor("float32", h, [1, Hd]) });
    assert.equal(logits.dims.join(","), `1,${V}`);
    let best = 0; for (let v = 1; v < V; v++) if (logits.data[v] > logits.data[best]) best = v;
    const js = headArgmax(h, table, Hd);
    assert.equal(best, js.id);
    assert.ok(Math.abs(logits.data[best] - js.logit) < 1e-3);
  }
  assert.throws(() => headGraphBytes(table.subarray(1), V, Hd), /expected/);
});

test("generate takes the head's tokens from the head session when the model has one", async () => {
  const f = fakeModel();
  const seen = [];
  f.m.headSession = async () => ({ run: async ({ hidden }) => { seen.push(hidden.dims[1]); const l = new Float32Array(V); l[IM_END] = 5; return { logits: { data: l } }; } });
  f.text.script = [0, LETTERS[0]];
  const d = await f.m.decide(REQ, { keepState: true });
  f.text.script = [9];   // the fake graph's hidden row would make the JS head answer token 9; the session says <|im_end|>
  const g = await d.session.generate("Explain.");
  assert.equal(g.text, ""); assert.equal(g.finishReason, "stop");
  assert.deepEqual(seen, [H]);
  f.m.headSession = async () => { throw new Error("no ort"); };   // a head that cannot be built falls back to the JavaScript loop
  f.m.ortHead = null;
  f.text.script = [9, IM_END];
  assert.equal((await d.session.generate("Explain.")).text, "t9");
  d.session.dispose();
});
