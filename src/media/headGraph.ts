// The tied LM head as a one-node ONNX graph (Cast float16 -> float32, constant-folded at load, then Gemm hidden [1,H] x table^T), so the vocabulary
// scores run in ONNX Runtime's multithreaded kernels instead of a JavaScript loop. Hand-encoded ModelProto: no onnx dependency.

const enc = new TextEncoder();
const varint = (n: number): number[] => { const o: number[] = []; while (n > 127) { o.push((n & 127) | 128); n = Math.floor(n / 128); } o.push(n); return o; };
const cat = (parts: Uint8Array[]): Uint8Array => { const o = new Uint8Array(parts.reduce((a, p) => a + p.length, 0)); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o; };
const len = (field: number, b: Uint8Array): Uint8Array => cat([Uint8Array.from(varint((field << 3) | 2)), Uint8Array.from(varint(b.length)), b]);
const int = (field: number, n: number): Uint8Array => Uint8Array.from([...varint(field << 3), ...varint(n)]);
const str = (field: number, s: string): Uint8Array => len(field, enc.encode(s));
const attrInt = (name: string, v: number): Uint8Array => cat([str(1, name), int(3, v), int(20, 2)]);
const node = (op: string, ins: string[], outs: string[], attrs: Uint8Array[] = []): Uint8Array =>
  cat([...ins.map((s) => str(1, s)), ...outs.map((s) => str(2, s)), str(4, op), ...attrs.map((a) => len(5, a))]);
const valueInfo = (name: string, dims: number[]): Uint8Array =>
  cat([str(1, name), len(2, len(1, cat([int(1, 1), len(2, cat(dims.map((d) => len(1, int(1, d)))))])))]);

/** ONNX bytes of: logits[1,V] = hidden[1,H] . table[V,H]^T, with the table given as float16 raw data. */
export function headGraphBytes(table: Uint16Array, vocab: number, hidden: number): Uint8Array {
  if (table.length !== vocab * hidden) throw new Error(`head graph: table has ${table.length} values, expected ${vocab} x ${hidden}`);
  const raw = new Uint8Array(table.buffer, table.byteOffset, table.byteLength);
  const w = cat([int(1, vocab), int(1, hidden), int(2, 10), str(8, "W16"), len(9, raw)]);
  const graph = cat([
    len(1, node("Cast", ["W16"], ["W32"], [attrInt("to", 1)])),
    len(1, node("Gemm", ["hidden", "W32"], ["logits"], [attrInt("transB", 1)])),
    str(2, "lm_head"), len(5, w), len(11, valueInfo("hidden", [1, hidden])), len(12, valueInfo("logits", [1, vocab])),
  ]);
  return cat([int(1, 8), len(7, graph), len(8, int(2, 17))]);
}
