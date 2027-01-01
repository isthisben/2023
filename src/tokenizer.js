// Qwen's NFC + byte-level BPE. Packing merge edges numerically avoids
// reconstructing a 248k-entry dictionary of escaped Unicode spellings.
class Tokenizer {
  constructor(bytes) {
    const [count, edges] = new Uint32Array(bytes.buffer, 0, 2);
    this.count = count;
    this.offsets = new Uint32Array(bytes.buffer, 8, count + 1);
    const start = 8 + this.offsets.byteLength;
    this.edges = new Uint32Array(bytes.buffer, start, 3 * edges);
    this.data = bytes.subarray(start + this.edges.byteLength);
    this.rank = new Map();
    for (let i = 0; i < this.edges.length; i += 3)
      this.rank.set(this.edges[i] * 262144 + this.edges[i+1], i);
    this.bytes = new Uint32Array(256);
    for (let i = 0; i < 256; i++) this.bytes[this.piece(i)[0]] = i;
    this.encoder = new TextEncoder();
  }
  piece(id) { return this.data.subarray(this.offsets[id], this.offsets[id + 1]); }
  decode(ids) {
    const decoder = new TextDecoder();
    return ids.map(id => decoder.decode(this.piece(id), {stream:true})).join("") + decoder.decode();
  }
  encode(text) {
    const out = [];
    // The pinned tokenizer.json Split regex, with case folding for English suffixes.
    const re = /'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
    for (const [part] of text.normalize("NFC").matchAll(re)) {
      const ids = Array.from(this.encoder.encode(part), b => this.bytes[b]);
      if (ids.length > 1) this.merge(ids);
      for (const id of ids) out.push(id);
    }
    return out;
  }
  merge(ids) {
    if (ids.length > 512) return this.mergeLong(ids);
    // At a given rank all independent occurrences are equivalent. Merge them
    // left-to-right in one pass so pasted repeated whitespace stays cheap.
    while (ids.length > 1) {
      let best = Infinity;
      for (let i = 1; i < ids.length; i++) {
        const r = this.rank.get(ids[i-1] * 262144 + ids[i]);
        if (r < best) best = r;
      }
      if (!Number.isFinite(best)) return;
      const a = this.edges[best], b = this.edges[best+1], c = this.edges[best+2];
      let p = 0;
      for (let i = 0; i < ids.length; i++) {
        if (ids[i] === a && ids[i+1] === b) { ids[p++] = c; i++; }
        else ids[p++] = ids[i];
      }
      ids.length = p;
    }
  }
  // An unbroken paste (e.g. Chinese prose) can be tens of thousands of
  // bytes. Keep adjacent pairs in a min-heap ordered by rank, then position.
  // Merging two pieces invalidates only the pairs touching those pieces.
  mergeLong(ids) {
    const n = ids.length, prev = new Int32Array(n), next = new Int32Array(n);
    const heap = [];
    const offer = i => {
      if (i < 0 || next[i] >= n) return;
      const r = this.rank.get(ids[i] * 262144 + ids[next[i]]);
      if (r === undefined) return;
      const value = r * n + i;
      let j = heap.length;
      while (j > 0) {
        const p = (j-1) >> 1;
        if (heap[p] <= value) break;
        heap[j] = heap[p];
        j = p;
      }
      heap[j] = value;
    };
    for (let i=0; i<n; i++) {
      prev[i] = i-1; next[i] = i+1;
      offer(i);
    }
    while (heap.length) {
      const value = heap[0], last = heap.pop();
      if (heap.length) {
        let j = 0;
        for (;;) {
          let k = 2*j+1;
          if (k >= heap.length) break;
          if (k+1 < heap.length && heap[k+1] < heap[k]) k++;
          if (heap[k] >= last) break;
          heap[j] = heap[k];
          j = k;
        }
        heap[j] = last;
      }
      const i = value % n, r = (value-i)/n, j = next[i];
      if (ids[i] !== this.edges[r] || ids[j] !== this.edges[r+1]) continue;
      ids[i] = this.edges[r+2]; ids[j] = -1;
      next[i] = next[j];
      if (next[i] < n) prev[next[i]] = i;
      offer(prev[i]); offer(i);
    }
    let p = 0;
    for (let i=0; i<n; i=next[i]) ids[p++] = ids[i];
    ids.length = p;
  }
  prompt(text, continuing = false, think = false) {
    // Add control tokens exclusively here. Angle brackets pasted by the user
    // are ordinary text and cannot splice a new ChatML role into the context.
    const v=this.count;
    const user = [v-4, 846, 198, ...this.encode(text.trim()), v-3, 198];
    const assistant = [v-4, v-6, 198, v-2, ...(think ? [198] : [271, v-1, 271])];
    return [...(continuing ? [v-3, 198] : []), ...user, ...assistant];
  }
}
