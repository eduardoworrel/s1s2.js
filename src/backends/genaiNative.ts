// genai graph on onnxruntime-genai's own generation loop (its C API, through koffi), for Node. The library still does
// everything else (template, tokenizer, S1 readouts, heads, forecast readers, continuation); this backend only feeds tokens
// and reads rows. The model state stays on the device between tokens: onnxruntime-node keeps outputs on the host
// (its SessionOptions.preferredOutputLocation is "available only in ONNXRuntime Web"), so with CUDA every decoded token
// moved the whole cache through the CPU; here a decoded token is one AppendTokens on the same generator.
//
// A genai generator is mutable: continuing from a kept state advances it. A StateHandle therefore owns its generator
// until a continuation consumes it; using a consumed handle again re-feeds its prefix on a new generator (same result,
// one more prefill). Hybrid models (recurrent layers, e.g. GatedDeltaNet) cannot rewind, so nothing here rewinds.

import type { Backend, GenerateOptions, PrefillResult, StateHandle, Want } from "../backend.js";
import { checkContinuation, checkPositions, createGate, resolveGenerateOptions } from "../backend.js";
import { mulberry32, sample, assertFiniteRow } from "./common.js";

export interface GenaiNativeOptions {
  /** Path of libonnxruntime-genai (the onnxruntime-genai wheel or release ships it). */
  library: string;
  /** Folder with genai_config.json and the graph (the build's model file folder). */
  modelDir: string;
  /** Execution provider for genai ("cuda", "cpu", ...); default "cuda". */
  provider?: string;
  /** Graph output with the hidden state (build.hiddenOutput); null = logits only. */
  hiddenOutput?: string | null;
  /** Graph output with the forecast layer (build.forecastOutput); null = none. */
  forecastOutput?: string | null;
  eos: Set<number>;
  /** Longest sequence one generator holds (prompt + continuation + generated). Default 4096. */
  maxLength?: number;
  /** The koffi module (default: import("koffi")). */
  koffi?: any;
}

/* eslint-disable @typescript-eslint/no-explicit-any */
type Ptr = any;

interface Api {
  check(r: Ptr, what: string): void;
  createModel(dir: string, provider: string): Ptr;
  createGenerator(model: Ptr, maxLength: number): Ptr;
  append(gen: Ptr, ids: number[]): void;
  logits(gen: Ptr): Float32Array;
  output(gen: Ptr, name: string): { data: Float32Array; dims: number[] };
  /** Snapshot of the recurrent state at the current length (hybrid models), so rewind(len) restores it. */
  snapshot(gen: Ptr): void;
  /** Back to `len` tokens: the KV cache is cropped and the recurrent state restored from the snapshot taken there. */
  rewind(gen: Ptr, len: number): void;
  /** genai's own search step (greedy params): the next token id. */
  next(gen: Ptr): number;
  destroyGenerator(gen: Ptr): void;
  destroyModel(model: Ptr): void;
}

const F32 = 1, F16 = 10;

function half(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

function bindApi(koffi: any, library: string): Api {
  const lib = koffi.load(library);
  for (const t of ["OgaResult", "OgaConfig", "OgaModel", "OgaGeneratorParams", "OgaGenerator", "OgaTensor"]) koffi.opaque(t);
  const f = (proto: string) => lib.func(proto);
  const ResultGetError = f("const char* OgaResultGetError(OgaResult* r)");
  const DestroyResult = f("void OgaDestroyResult(OgaResult* r)");
  const CreateConfig = f("OgaResult* OgaCreateConfig(const char* path, _Out_ OgaConfig** out)");
  const ClearProviders = f("OgaResult* OgaConfigClearProviders(OgaConfig* c)");
  const AppendProvider = f("OgaResult* OgaConfigAppendProvider(OgaConfig* c, const char* p)");
  const CreateModelFromConfig = f("OgaResult* OgaCreateModelFromConfig(OgaConfig* c, _Out_ OgaModel** out)");
  const DestroyConfig = f("void OgaDestroyConfig(OgaConfig* c)");
  const DestroyModel = f("void OgaDestroyModel(OgaModel* m)");
  const CreateParams = f("OgaResult* OgaCreateGeneratorParams(OgaModel* m, _Out_ OgaGeneratorParams** out)");
  const SetNumber = f("OgaResult* OgaGeneratorParamsSetSearchNumber(OgaGeneratorParams* p, const char* name, double v)");
  const SetBool = f("OgaResult* OgaGeneratorParamsSetSearchBool(OgaGeneratorParams* p, const char* name, bool v)");
  const DestroyParams = f("void OgaDestroyGeneratorParams(OgaGeneratorParams* p)");
  const CreateGenerator = f("OgaResult* OgaCreateGenerator(OgaModel* m, OgaGeneratorParams* p, _Out_ OgaGenerator** out)");
  const DestroyGenerator = f("void OgaDestroyGenerator(OgaGenerator* g)");
  const AppendTokens = f("OgaResult* OgaGenerator_AppendTokens(OgaGenerator* g, const int32_t* ids, size_t n)");
  const GetLogits = f("OgaResult* OgaGenerator_GetLogits(OgaGenerator* g, _Out_ OgaTensor** out)");
  const GetOutput = f("OgaResult* OgaGenerator_GetOutput(OgaGenerator* g, const char* name, _Out_ OgaTensor** out)");
  const DestroyTensor = f("void OgaDestroyTensor(OgaTensor* t)");
  const SnapshotState = f("OgaResult* OgaGenerator_SnapshotState(OgaGenerator* g)");
  const RewindTo = f("OgaResult* OgaGenerator_RewindTo(OgaGenerator* g, size_t n)");
  const GenerateNextToken = f("OgaResult* OgaGenerator_GenerateNextToken(OgaGenerator* g)");
  const GetNextTokens = f("OgaResult* OgaGenerator_GetNextTokens(OgaGenerator* g, _Out_ int32_t** out, _Out_ size_t* n)");
  const TensorType = f("OgaResult* OgaTensorGetType(OgaTensor* t, _Out_ int* out)");
  const TensorRank = f("OgaResult* OgaTensorGetShapeRank(OgaTensor* t, _Out_ size_t* out)");
  const TensorShape = f("OgaResult* OgaTensorGetShape(OgaTensor* t, int64_t* dims, size_t n)");
  const TensorData = f("OgaResult* OgaTensorGetData(OgaTensor* t, _Out_ void** out)");

  const check = (r: Ptr, what: string) => {
    if (!r) return;
    const msg = ResultGetError(r);
    DestroyResult(r);
    throw new Error(`genai-native: ${what}: ${msg}`);
  };
  const readTensor = (t: Ptr): { data: Float32Array; dims: number[] } => {
    try {
      const type = [0], rank = [0];
      check(TensorType(t, type), "tensor type");
      check(TensorRank(t, rank), "tensor rank");
      const dims64 = new BigInt64Array(Number(rank[0]));
      check(TensorShape(t, dims64, dims64.length), "tensor shape");
      const dims = Array.from(dims64, Number);
      const n = dims.reduce((a, b) => a * b, 1);
      const out = [null];
      check(TensorData(t, out), "tensor data");
      if (type[0] === F32) return { data: new Float32Array(koffi.decode(out[0], koffi.array("float", n, "Typed"))), dims };
      if (type[0] === F16) {
        const raw = koffi.decode(out[0], koffi.array("uint16_t", n, "Typed")) as Uint16Array;
        const data = new Float32Array(n);
        for (let i = 0; i < n; i++) data[i] = half(raw[i]);
        return { data, dims };
      }
      throw new Error(`genai-native: tensor element type ${type[0]} is not float32/float16`);
    } finally { DestroyTensor(t); }
  };
  return {
    check,
    createModel(dir, provider) {
      const c = [null];
      check(CreateConfig(dir, c), `config ${dir}`);
      try {
        check(ClearProviders(c[0]), "clear providers");
        if (provider !== "cpu") check(AppendProvider(c[0], provider), `provider ${provider}`);
        const m = [null];
        check(CreateModelFromConfig(c[0], m), "model");
        return m[0];
      } finally { DestroyConfig(c[0]); }
    },
    createGenerator(model, maxLength) {
      const p = [null];
      check(CreateParams(model, p), "generator params");
      try {
        check(SetNumber(p[0], "max_length", maxLength), "max_length");
        check(SetBool(p[0], "do_sample", false), "do_sample");
        const g = [null];
        check(CreateGenerator(model, p[0], g), "generator");
        return g[0];
      } finally { DestroyParams(p[0]); }
    },
    append(gen, ids) {
      const a = Int32Array.from(ids);
      check(AppendTokens(gen, a, a.length), "append tokens");
    },
    logits(gen) {
      const t = [null];
      check(GetLogits(gen, t), "logits");
      const { data, dims } = readTensor(t[0]);
      const V = dims[dims.length - 1];
      return data.subarray(data.length - V);
    },
    output(gen, name) {
      const t = [null];
      check(GetOutput(gen, name, t), `output ${name}`);
      return readTensor(t[0]);
    },
    snapshot(gen) { check(SnapshotState(gen), "snapshot state"); },
    rewind(gen, len) { check(RewindTo(gen, len), "rewind"); },
    next(gen) {
      check(GenerateNextToken(gen), "generate next token");
      const p = [null], n = [0];
      check(GetNextTokens(gen, p, n), "next tokens");
      return koffi.decode(p[0], "int32_t") as number;
    },
    destroyGenerator: (g) => DestroyGenerator(g),
    destroyModel: (m) => DestroyModel(m),
  };
}

export interface GenaiNativeBackend extends Backend { kind: "genai" }

export async function createGenaiNative(opts: GenaiNativeOptions): Promise<GenaiNativeBackend> {
  if (!(opts.eos instanceof Set) || !opts.eos.size) throw new Error("genai-native: opts.eos (Set of EOS ids from the manifest) is required");
  const koffi = opts.koffi ?? ((await import("koffi" as string)) as any).default;
  const api = bindApi(koffi, opts.library);
  const model = api.createModel(opts.modelDir, opts.provider ?? "cuda");
  const maxLength = Math.max(64, Math.floor(opts.maxLength ?? 4096));
  const hiddenName = opts.hiddenOutput ?? null, extraName = opts.forecastOutput ?? null;
  const gate = createGate("genai-native");
  const eos = opts.eos;

  // One live generator per handle; `consumed` once a continuation advanced it.
  interface Live { gen: Ptr; ids: number[]; consumed: boolean; disposed: boolean }
  const lives = new WeakMap<StateHandle, Live>();
  const release = (l: Live) => { if (!l.disposed && !l.consumed) { l.disposed = true; api.destroyGenerator(l.gen); } };
  const handle = (gen: Ptr, ids: number[]): StateHandle => {
    api.snapshot(gen);
    const l: Live = { gen, ids: ids.slice(), consumed: false, disposed: false };
    const h: StateHandle = { ids: l.ids, dispose: async () => {
      let r: (() => void) | null = null;
      try { r = await gate.acquire(); } catch { /* backend disposed */ }
      try { release(l); lives.delete(h); } finally { r?.(); }
    } };
    lives.set(h, l);
    return h;
  };

  /** A generator at the end of h's ids: h's own (consumed now), or a new one fed with h's ids when h was used before. */
  const takeFrom = (h: StateHandle): Ptr => {
    const l = lives.get(h);
    if (!l || l.disposed) throw new Error("genai-native: unknown or released state handle");
    if (!l.consumed) { l.consumed = true; return l.gen; }
    const g = api.createGenerator(model, maxLength);
    try { api.append(g, l.ids); } catch (e) { api.destroyGenerator(g); throw e; }
    return g;
  };

  const rowsOf = (out: { data: Float32Array; dims: number[] }, chunkStart: number, chunkLen: number, positions: number[], name: string): Float32Array[] => {
    const D = out.dims[out.dims.length - 1];
    const rows = out.data.length / D;
    // genai returns the output of the last AppendTokens call: chunkLen rows (or 1 when the graph keeps only the last).
    return positions.map((p) => {
      const i = rows === chunkLen ? p - chunkStart : rows - 1;
      if (i < 0 || i >= rows || (rows !== chunkLen && p !== chunkStart + chunkLen - 1)) throw new Error(`genai-native: ${name} has ${rows} rows for a chunk of ${chunkLen}; position ${p} is not readable`);
      const row = out.data.slice(i * D, (i + 1) * D);
      assertFiniteRow("genai-native", name, row);
      return row;
    });
  };

  /** Feed ids[start..] on gen, read the wanted rows, keep gen (handle) or destroy it. */
  const feed = (gen: Ptr, ids: number[], start: number, want: Want, keep: boolean | undefined): PrefillResult => {
    let kept = false;
    try {
      api.append(gen, ids.slice(start));
      const n = ids.length - start;
      const res: PrefillResult = {
        hiddens: want.positions.length ? rowsOf(api.output(gen, hiddenName!), start, n, want.positions, hiddenName!) : [],
        lastLogits: api.logits(gen),
      };
      if (want.extra?.positions.length) res.extra = rowsOf(api.output(gen, extraName!), start, n, want.extra.positions, extraName!);
      if (keep) { res.state = handle(gen, ids); kept = true; }
      return res;
    } finally { if (!kept) api.destroyGenerator(gen); }
  };
  /** Feed ids[start..] on a generator that is not ours to destroy, and read the wanted rows. */
  const readOnly = (gen: Ptr, ids: number[], start: number, want: Want): PrefillResult => {
    api.append(gen, ids.slice(start));
    const n = ids.length - start;
    const res: PrefillResult = {
      hiddens: want.positions.length ? rowsOf(api.output(gen, hiddenName!), start, n, want.positions, hiddenName!) : [],
      lastLogits: api.logits(gen),
    };
    if (want.extra?.positions.length) res.extra = rowsOf(api.output(gen, extraName!), start, n, want.extra.positions, extraName!);
    return res;
  };
  const need = (want: Want) => {
    if (want.positions.length && !hiddenName) throw new Error("genai-native: this build has no hidden output; use method 'logits'");
    if (want.extra?.positions.length && !extraName) throw new Error("forecast unsupported: this build exposes no forecast layer");
  };

  async function* decode(gen: Ptr, o: GenerateOptions) {
    const g = resolveGenerateOptions(o);
    const rand = mulberry32(g.seed);
    try {
      if (g.maxNewTokens === 0) return;
      // Greedy without a repetition penalty: genai's own search picks the same token (argmax) on the device, without
      // copying the logits to the host each step.
      if (g.temperature <= 0 && g.repetitionPenalty === 1) {
        for (let s = 0; s < g.maxNewTokens; s++) {
          if (o.signal?.aborted) break;
          const tid = api.next(gen);
          if (eos.has(tid)) break;
          yield tid;
        }
        return;
      }
      let logits = api.logits(gen);
      const out: number[] = [];
      for (let s = 0; s < g.maxNewTokens; s++) {
        if (o.signal?.aborted) break;
        const tid = sample(logits, out, rand, g);
        if (eos.has(tid)) break;
        out.push(tid); yield tid;
        if (o.signal?.aborted || s + 1 >= g.maxNewTokens) break;
        api.append(gen, [tid]);
        logits = api.logits(gen);
      }
    } finally { api.destroyGenerator(gen); }
  }

  const self: GenaiNativeBackend = {
    kind: "genai",
    minBlock: 0,
    hiddenName,
    extraName,
    async prefill(ids, want, o = {}) {
      gate.assertLive(); checkPositions("genai-native", ids, [...want.positions, ...(want.extra?.positions ?? [])]); need(want);
      const rel = await gate.acquire();
      try { return feed(api.createGenerator(model, maxLength), ids, 0, want, o.keep); } finally { rel(); }
    },
    async snapshot(ids) {
      gate.assertLive();
      if (!ids.length) throw new Error("genai-native: snapshot of empty ids");
      const rel = await gate.acquire();
      try {
        const g = api.createGenerator(model, maxLength);
        try { api.append(g, ids); } catch (e) { api.destroyGenerator(g); throw e; }
        return handle(g, ids);
      } finally { rel(); }
    },
    async prefillFrom(h, ids, want, o = {}) {
      gate.assertLive();
      const k = checkContinuation("genai-native", h, ids, [...want.positions, ...(want.extra?.positions ?? [])]); need(want);
      const rel = await gate.acquire();
      try {
        const l = lives.get(h);
        // Several questions on one shared prefix (decide many): read this one's suffix, then rewind to the snapshot at
        // the prefix, so the next question continues the same prefill instead of feeding the prefix again.
        if (!o.keep && l && !l.consumed && !l.disposed) {
          try { return readOnly(l.gen, ids, k, want); } finally { api.rewind(l.gen, k); }
        }
        return feed(takeFrom(h), ids, k, want, o.keep);
      } finally { rel(); }
    },
    async *generate(ids, o) {
      gate.assertLive();
      if (!ids.length) throw new Error("generate: empty ids");
      const rel = await gate.acquire();
      try {
        const gen = api.createGenerator(model, maxLength);
        try { api.append(gen, ids); } catch (e) { api.destroyGenerator(gen); throw e; }
        yield* decode(gen, o);
      } finally { rel(); }
    },
    async *generateFrom(h, ids, o) {
      gate.assertLive();
      const k = checkContinuation("genai-native", h, ids, []);
      const rel = await gate.acquire();
      try {
        const gen = takeFrom(h);
        try { api.append(gen, ids.slice(k)); } catch (e) { api.destroyGenerator(gen); throw e; }
        yield* decode(gen, o);
      } finally { rel(); }
    },
    dispose() { return gate.dispose(() => api.destroyModel(model)); },
  };
  return self;
}
