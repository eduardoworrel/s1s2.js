// genaiNative backend against a mock of the onnxruntime-genai C API (as koffi exposes it): no GPU, no native library.
// The mock generator keeps its token list; logits favour (last token + 1) % V; hidden_states/aux rows hold the token id.
import test from "node:test";
import assert from "node:assert/strict";
import { createGenaiNative } from "../dist/index.js";

const V = 16, H = 3, EOS = new Set([15]);

function mockKoffi() {
  const st = { appended: 0, created: 0, destroyed: 0, next: 0, snapshots: 0, rewinds: 0 };
  const gens = new Map();
  let nextId = 1;
  const ptr = (o) => { const id = nextId++; gens.set(id, o); return id; };
  const tensor = (type, dims, data) => ptr({ tensor: true, type, dims, data });
  const logitsFor = (toks) => { const l = new Float32Array(V); l[((toks.at(-1) ?? 0) + 1) % V] = 5; return l; };
  const fns = {
    OgaResultGetError: () => "mock error", OgaDestroyResult: () => {},
    OgaCreateConfig: (path, out) => { out[0] = ptr({ config: path }); return null; },
    OgaConfigClearProviders: () => null, OgaConfigAppendProvider: () => null,
    OgaCreateModelFromConfig: (c, out) => { out[0] = ptr({ model: true }); return null; },
    OgaDestroyConfig: () => {}, OgaDestroyModel: () => {},
    OgaCreateGeneratorParams: (m, out) => { out[0] = ptr({ params: {} }); return null; },
    OgaGeneratorParamsSetSearchNumber: (p, k, v) => { gens.get(p).params[k] = v; return null; },
    OgaGeneratorParamsSetSearchBool: (p, k, v) => { gens.get(p).params[k] = v; return null; },
    OgaDestroyGeneratorParams: () => {},
    OgaCreateGenerator: (m, p, out) => { st.created++; out[0] = ptr({ toks: [], chunk: [], snap: null }); return null; },
    OgaDestroyGenerator: (g) => { st.destroyed++; gens.delete(g); },
    OgaGenerator_AppendTokens: (g, a, n) => { const G = gens.get(g); const ids = Array.from(a).slice(0, n); st.appended += n; G.toks.push(...ids); G.chunk = ids; return null; },
    OgaGenerator_GetLogits: (g, out) => { out[0] = tensor(1, [1, 1, V], logitsFor(gens.get(g).toks)); return null; },
    OgaGenerator_GetOutput: (g, name, out) => {
      const c = gens.get(g).chunk, D = name === "aux_hidden_states" ? 2 * H : H, d = new Float32Array(c.length * D);
      c.forEach((t, i) => d.fill(t, i * D, (i + 1) * D));
      out[0] = tensor(1, [1, c.length, D], d); return null;
    },
    OgaDestroyTensor: (t) => gens.delete(t),
    OgaTensorGetType: (t, out) => { out[0] = gens.get(t).type; return null; },
    OgaTensorGetShapeRank: (t, out) => { out[0] = gens.get(t).dims.length; return null; },
    OgaTensorGetShape: (t, dims) => { gens.get(t).dims.forEach((v, i) => { dims[i] = BigInt(v); }); return null; },
    OgaTensorGetData: (t, out) => { out[0] = { buf: gens.get(t).data }; return null; },
    OgaGenerator_SnapshotState: (g) => { st.snapshots++; gens.get(g).snap = gens.get(g).toks.length; return null; },
    OgaGenerator_RewindTo: (g, n) => { st.rewinds++; const G = gens.get(g); assert.equal(G.snap, n, "rewind to the snapshot length"); G.toks.length = n; return null; },
    OgaGenerator_GenerateNextToken: (g) => { st.next++; const G = gens.get(g); const t = ((G.toks.at(-1) ?? 0) + 1) % V; G.toks.push(t); G.last = t; G.chunk = [t]; return null; },
    OgaGenerator_GetNextTokens: (g, out, n) => { out[0] = { buf: Int32Array.of(gens.get(g).last) }; n[0] = 1; return null; },
  };
  const koffi = {
    load: () => ({ func: (proto) => { const name = proto.match(/\b(Oga\w+)\(/)[1]; if (!fns[name]) throw new Error("mock: " + name); return fns[name]; } }),
    opaque: () => {},
    array: (type, n) => ({ type, n }),
    decode: (p, t) => (typeof t === "string" ? p.buf[0] : t.type === "float" ? Float32Array.from(p.buf.slice(0, t.n)) : Uint16Array.from(p.buf.slice(0, t.n))),
  };
  return { koffi, st };
}

const make = async (m) => createGenaiNative({ library: "mock.so", modelDir: "/m", eos: EOS, hiddenOutput: "hidden_states", forecastOutput: "aux_hidden_states", koffi: m.koffi });

test("prefill reads hidden and forecast rows at the asked positions and the last logits", async () => {
  const m = mockKoffi(), b = await make(m);
  const r = await b.prefill([3, 4, 5, 6], { positions: [1, 3], extra: { positions: [2] } });
  assert.deepEqual(r.hiddens.map((h) => Array.from(h)), [[4, 4, 4], [6, 6, 6]]);
  assert.deepEqual(Array.from(r.extra[0]), [5, 5, 5, 5, 5, 5]);
  assert.equal(r.lastLogits.indexOf(5), 7);
  assert.equal(m.st.destroyed, 1, "a prefill without keep frees its generator");
});

test("several questions on one kept prefix read their own suffix and rewind: the prefix is fed once", async () => {
  const m = mockKoffi(), b = await make(m);
  const h = await b.snapshot([1, 2, 3]);
  const a1 = await b.prefillFrom(h, [1, 2, 3, 9, 10], { positions: [4] });
  const a2 = await b.prefillFrom(h, [1, 2, 3, 11], { positions: [3] });
  const a1again = await b.prefillFrom(h, [1, 2, 3, 9, 10], { positions: [4] });
  assert.deepEqual(Array.from(a1.hiddens[0]), [10, 10, 10]);
  assert.deepEqual(Array.from(a2.hiddens[0]), [11, 11, 11]);
  assert.deepEqual(Array.from(a1again.lastLogits), Array.from(a1.lastLogits), "same answer after the rewind");
  assert.equal(m.st.created, 1, "one generator for the prefix and every question");
  assert.equal(m.st.appended, 3 + 2 + 1 + 2, "the prefix is fed once, each question only its suffix");
  assert.equal(m.st.rewinds, 3);
});

test("greedy generation from a kept decision state uses genai's own step and stops at EOS", async () => {
  const m = mockKoffi(), b = await make(m);
  const r = await b.prefill([10, 11], { positions: [] }, { keep: true });
  const out = [];
  for await (const t of b.generateFrom(r.state, [10, 11, 12], { temperature: 0, maxNewTokens: 8 })) out.push(t);
  assert.deepEqual(out, [13, 14], "13, 14, then 15 is EOS");
  assert.equal(m.st.next, 3, "three genai steps (the third returned EOS)");
});

test("a kept state consumed by a continuation is fed again (same result) when used once more", async () => {
  const m = mockKoffi(), b = await make(m);
  const r = await b.prefill([2, 3], { positions: [] }, { keep: true });
  const first = [];
  for await (const t of b.generateFrom(r.state, [2, 3, 4], { temperature: 0, maxNewTokens: 2 })) first.push(t);
  const again = [];
  for await (const t of b.generateFrom(r.state, [2, 3, 4], { temperature: 0, maxNewTokens: 2 })) again.push(t);
  assert.deepEqual(again, first);
  assert.equal(m.st.created, 2, "the second continuation re-feeds the prefix on a new generator");
});
