// png-squeeze: lossless PNG re-encoder that hunts for the smallest valid file.
//
// Reads /input/<id>/image.png (1280x720 RGBA, stored) and writes the same
// pixels to /output/<id>/image.png using only IHDR, PLTE, tRNS, IDAT, IEND.
//
// Method, all original code in this one file:
//   1. Decode the stored PNG (own parser + zlib inflate + unfilter).
//   2. Analyse the pixels and pick the leanest colour model that stays
//      lossless: palette (type 3) when <= 256 distinct RGBA values, grey
//      (type 0), grey+alpha (type 4), RGB (type 2, with tRNS when a single
//      fully transparent colour exists), else RGBA (type 6).
//   3. Race filter strategies: the fixed filters and per-row adaptive
//      filtering (priced by signed residuals and by an entropy model of
//      the image's own residuals) compete at zlib level 6. On drawn
//      screenshots the unfiltered stream often wins: whole rows repeat
//      verbatim, which LZ77 eats directly.
//   4. Deflate the winner with an own optimal-parse compressor (hash-chain
//      LZ77 with match inheritance, iterative dynamic-programming parse
//      priced with Huffman code lengths, package-merge length-limited
//      codes, entropy-chosen block splitting). Node's zlib at level 9
//      runs as a rival and the smaller stream wins.
//   5. Deterministic: fixed work per image, no clock, no randomness, so two
//      runs write identical bytes.

import { deflateSync, inflateSync } from "node:zlib";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// The harness mounts the instance at /input and answers at /output; its
// drivers name the same directories through these variables (on the
// container drivers they hold exactly "/input" and "/output").
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// ---------------------------------------------------------------------------
// Small utilities: CRC-32 (PNG), Adler-32 (zlib), bit writer (deflate).
// ---------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf, start, len) {
  let c = 0xffffffff;
  for (let i = start; i < start + len; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(buf) {
  let a = 1;
  let b = 0;
  let i = 0;
  while (i < buf.length) {
    const end = Math.min(i + 65536, buf.length);
    for (; i < end; i++) {
      a += buf[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

class BitWriter {
  constructor(capacity) {
    this.buf = new Uint8Array(capacity);
    this.pos = 0; // byte position
    this.bit = 0; // bits filled in current byte
  }
  grow(need) {
    if (this.pos + need <= this.buf.length) return;
    const next = new Uint8Array(Math.max(this.buf.length * 2, this.pos + need));
    next.set(this.buf);
    this.buf = next;
  }
  bits(value, count) {
    // deflate stores most fields LSB-first
    let v = value;
    let n = count;
    while (n > 0) {
      this.grow(2);
      const take = Math.min(n, 8 - this.bit);
      this.buf[this.pos] |= (v & ((1 << take) - 1)) << this.bit;
      v >>>= take;
      n -= take;
      this.bit += take;
      if (this.bit === 8) {
        this.bit = 0;
        this.pos++;
      }
    }
  }
  huff(code, len) {
    // Huffman codes are stored MSB-first: reverse the code bits
    let rev = 0;
    let c = code;
    for (let i = 0; i < len; i++) {
      rev = (rev << 1) | (c & 1);
      c >>>= 1;
    }
    this.bits(rev, len);
  }
  finish() {
    const len = this.bit === 0 ? this.pos : this.pos + 1;
    return Buffer.from(this.buf.subarray(0, len));
  }
}

// ---------------------------------------------------------------------------
// PNG decoding of the input (colour type 6 stored, but unfilter is general).
// ---------------------------------------------------------------------------

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePng(buf) {
  if (buf.length < 8 || buf[0] !== 0x89 || buf[1] !== 0x50) throw new Error("not a png");
  let pos = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  const idat = [];
  while (pos + 8 <= buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString("ascii", pos + 4, pos + 8);
    if (type === "IHDR") {
      width = buf.readUInt32BE(pos + 8);
      height = buf.readUInt32BE(pos + 12);
      colourType = buf[pos + 17];
      if (buf[pos + 16] !== 8 || buf[pos + 18] !== 0) throw new Error("unexpected input format");
    } else if (type === "IDAT") {
      idat.push(buf.subarray(pos + 8, pos + 8 + len));
    } else if (type === "IEND") {
      break;
    }
    pos += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const bpp = 4; // input is RGBA
  const stride = width * bpp;
  const out = new Uint8Array(stride * height);
  let rp = 0;
  for (let y = 0; y < height; y++) {
    const filter = raw[rp++];
    const rowOff = y * stride;
    const upOff = rowOff - stride;
    for (let x = 0; x < stride; x++) {
      const v = raw[rp++];
      const left = x >= bpp ? out[rowOff + x - bpp] : 0;
      const up = y > 0 ? out[upOff + x] : 0;
      const upLeft = y > 0 && x >= bpp ? out[upOff + x - bpp] : 0;
      let r;
      if (filter === 0) r = v;
      else if (filter === 1) r = v + left;
      else if (filter === 2) r = v + up;
      else if (filter === 3) r = v + ((left + up) >> 1);
      else if (filter === 4) r = v + paeth(left, up, upLeft);
      else throw new Error("bad filter " + filter);
      out[rowOff + x] = r & 0xff;
    }
  }
  return { width, height, colourType, pixels: out };
}

// ---------------------------------------------------------------------------
// Pixel analysis and colour-model reduction.
// ---------------------------------------------------------------------------

function analyse(pixels, npix) {
  const colours = new Map();
  let allGrey = true;
  let allOpaque = true;
  let alphaBinary = true; // every alpha is 0 or 255
  let transparentColour = -1; // RGB of fully transparent pixels, if uniform
  let transparentUniform = true;
  let opaqueHasTransparentColour = false;
  for (let i = 0; i < npix; i++) {
    const o = i * 4;
    const r = pixels[o];
    const g = pixels[o + 1];
    const b = pixels[o + 2];
    const a = pixels[o + 3];
    if (r !== g || g !== b) allGrey = false;
    if (a !== 255) {
      allOpaque = false;
      if (a !== 0) alphaBinary = false;
      if (a === 0) {
        const rgb = (r << 16) | (g << 8) | b;
        if (transparentColour === -1) transparentColour = rgb;
        else if (transparentColour !== rgb) transparentUniform = false;
      }
    }
    const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
    colours.set(key, (colours.get(key) || 0) + 1);
    if (colours.size > 256 && !allGrey) {
      // Palette is impossible; keep scanning only for the cheap flags.
      // (Once grey is also impossible there is nothing left to learn except
      // alpha facts, which the loop above already tracks.)
    }
  }
  if (transparentColour !== -1) {
    // A type-2 tRNS marks every pixel of that RGB transparent, so no opaque
    // pixel may share it.
    for (let i = 0; i < npix; i++) {
      const o = i * 4;
      if (pixels[o + 3] === 255) {
        const rgb = (pixels[o] << 16) | (pixels[o + 1] << 8) | pixels[o + 2];
        if (rgb === transparentColour) {
          opaqueHasTransparentColour = true;
          break;
        }
      }
    }
  }
  return {
    colours,
    allGrey,
    allOpaque,
    alphaBinary,
    transparentColour,
    transparentUniform,
    opaqueHasTransparentColour,
  };
}

function paletteLayout(pixels, npix, info, sortMode) {
  // Two orderings race: by descending frequency (common indices become
  // small numbers) and by colour value (similar colours get neighbouring
  // indices, which the row filters predict better on gradients).
  const entries = [...info.colours.entries()];
  if (sortMode === "freq") entries.sort((x, y) => y[1] - x[1] || x[0] - y[0]);
  else entries.sort((x, y) => x[0] - y[0]);
  const index = new Map();
  const plte = new Uint8Array(entries.length * 3);
  const alphas = new Uint8Array(entries.length);
  entries.forEach(([key], i) => {
    index.set(key, i);
    plte[i * 3] = (key >>> 24) & 0xff;
    plte[i * 3 + 1] = (key >>> 16) & 0xff;
    plte[i * 3 + 2] = (key >>> 8) & 0xff;
    alphas[i] = key & 0xff;
  });
  let trns = null;
  let lastAlpha = alphas.length - 1;
  while (lastAlpha >= 0 && alphas[lastAlpha] === 255) lastAlpha--;
  if (lastAlpha >= 0) trns = alphas.subarray(0, lastAlpha + 1);
  const data = new Uint8Array(npix);
  for (let i = 0; i < npix; i++) {
    const o = i * 4;
    const key = ((pixels[o] << 24) | (pixels[o + 1] << 16) | (pixels[o + 2] << 8) | pixels[o + 3]) >>> 0;
    data[i] = index.get(key);
  }
  return { data, bpp: 1, colourType: 3, plte, trns };
}

// Builds the candidate encoded layouts for the image. Each is
// { data, bpp, colourType, plte, trns } with data row-major, no filter
// bytes. Every candidate is lossless; they race on compressed size.
function buildLayouts(pixels, npix, info) {
  // Grey wins over palette when both apply: real grey values filter better
  // than frequency-ordered indices, and there is no PLTE overhead.
  if (info.allGrey && info.allOpaque) {
    const data = new Uint8Array(npix);
    for (let i = 0; i < npix; i++) data[i] = pixels[i * 4];
    return [{ data, bpp: 1, colourType: 0, plte: null, trns: null }];
  }
  if (info.allGrey) {
    const data = new Uint8Array(npix * 2);
    for (let i = 0; i < npix; i++) {
      data[i * 2] = pixels[i * 4];
      data[i * 2 + 1] = pixels[i * 4 + 3];
    }
    return [{ data, bpp: 2, colourType: 4, plte: null, trns: null }];
  }
  if (info.colours.size <= 256) {
    return [paletteLayout(pixels, npix, info, "freq"), paletteLayout(pixels, npix, info, "value")];
  }
  if (info.allOpaque) {
    const data = new Uint8Array(npix * 3);
    for (let i = 0; i < npix; i++) {
      data[i * 3] = pixels[i * 4];
      data[i * 3 + 1] = pixels[i * 4 + 1];
      data[i * 3 + 2] = pixels[i * 4 + 2];
    }
    return [{ data, bpp: 3, colourType: 2, plte: null, trns: null }];
  }
  if (info.alphaBinary && info.transparentUniform && !info.opaqueHasTransparentColour) {
    // RGB + tRNS: one fully transparent colour, everything else opaque.
    const data = new Uint8Array(npix * 3);
    for (let i = 0; i < npix; i++) {
      data[i * 3] = pixels[i * 4];
      data[i * 3 + 1] = pixels[i * 4 + 1];
      data[i * 3 + 2] = pixels[i * 4 + 2];
    }
    const trns = new Uint8Array(6);
    trns[1] = (info.transparentColour >> 16) & 0xff;
    trns[3] = (info.transparentColour >> 8) & 0xff;
    trns[5] = info.transparentColour & 0xff;
    return [{ data, bpp: 3, colourType: 2, plte: null, trns }];
  }
  return [{ data: pixels, bpp: 4, colourType: 6, plte: null, trns: null }];
}

// ---------------------------------------------------------------------------
// Adaptive filtering. Each row tries all five filters; the winner minimises
// the sum of |signed residual|, the classic minimum-sum-of-absolute-
// differences heuristic, which tracks deflate cost well on screenshots.
// ---------------------------------------------------------------------------

function filterRowInto(src, srcOff, prev, prevOff, dst, dstOff, stride, bpp, filter) {
  if (filter === 0) {
    dst.set(src.subarray(srcOff, srcOff + stride), dstOff);
    return;
  }
  for (let x = 0; x < stride; x++) {
    const v = src[srcOff + x];
    const left = x >= bpp ? src[srcOff + x - bpp] : 0;
    const up = prev ? prev[prevOff + x] : 0;
    const upLeft = prev && x >= bpp ? prev[prevOff + x - bpp] : 0;
    let pred;
    if (filter === 1) pred = left;
    else if (filter === 2) pred = up;
    else if (filter === 3) pred = (left + up) >> 1;
    else pred = paeth(left, up, upLeft);
    dst[dstOff + x] = (v - pred) & 0xff;
  }
}

const SIGNED_TABLE = (() => {
  const t = new Float64Array(256);
  for (let v = 0; v < 256; v++) t[v] = v < 128 ? v : 256 - v;
  return t;
})();

function rowCost(buf, off, len, table) {
  let cost = 0;
  for (let i = off; i < off + len; i++) cost += table[buf[i]];
  return cost;
}

// Entropy cost model of a layout's bytes: filter everything with Paeth,
// histogram the residuals, price each byte value at -log2 of its frequency.
function modelTable(data, width, height, bpp) {
  const stride = width * bpp;
  const freq = new Float64Array(256);
  const scratch = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    filterRowInto(data, y * stride, y > 0 ? data : null, (y - 1) * stride, scratch, 0, stride, bpp, 4);
    for (let x = 0; x < stride; x++) freq[scratch[x]]++;
  }
  const total = width * height * bpp;
  const table = new Float64Array(256);
  for (let v = 0; v < 256; v++) table[v] = -Math.log2((freq[v] + 1) / (total + 256));
  return table;
}

function filterFixed(data, width, height, bpp, filter) {
  const stride = width * bpp;
  const out = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    out[y * (stride + 1)] = filter;
    filterRowInto(data, y * stride, y > 0 ? data : null, (y - 1) * stride, out, y * (stride + 1) + 1, stride, bpp, filter);
  }
  return out;
}

function filterImage(data, width, height, bpp, table) {
  const stride = width * bpp;
  const out = new Uint8Array((stride + 1) * height);
  const scratch = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const srcOff = y * stride;
    const prevOff = srcOff - stride;
    const prev = y > 0 ? data : null;
    let bestFilter = 0;
    let bestCost = Infinity;
    for (let f = 0; f < 5; f++) {
      filterRowInto(data, srcOff, prev, prevOff, scratch, 0, stride, bpp, f);
      const c = rowCost(scratch, 0, stride, table);
      if (c < bestCost) {
        bestCost = c;
        bestFilter = f;
      }
    }
    const dstOff = y * (stride + 1);
    out[dstOff] = bestFilter;
    filterRowInto(data, srcOff, prev, prevOff, out, dstOff + 1, stride, bpp, bestFilter);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Own deflate: hash-chain LZ77 + optimal parse + package-merge Huffman.
// ---------------------------------------------------------------------------

const LEN_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67,
  83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA = [
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5,
  5, 5, 0,
];
const DIST_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
  1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA = [
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11,
  11, 12, 12, 13, 13,
];

function lengthSymbol(len) {
  // index 0..28 into LEN_BASE for the given match length
  let lo = 0;
  let hi = 28;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (LEN_BASE[mid] <= len) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function distSymbol(dist) {
  let lo = 0;
  let hi = 29;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (DIST_BASE[mid] <= dist) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

// Longest match at every position (length capped at 258, distance <= 32768),
// found with 3-byte hash chains. Returns { lmax, dist } per position.
function findMatches(data, maxChain) {
  const n = data.length;
  const lmax = new Uint16Array(n);
  const dist = new Uint16Array(n);
  const HASH_BITS = 16;
  const head = new Int32Array(1 << HASH_BITS).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const hashAt = (i) =>
    ((data[i] * 0x1e35a7bd) ^ (data[i + 1] * 0x07ed9b21) ^ (data[i + 2] * 0x00265a93)) >>>
      (32 - HASH_BITS) &
    ((1 << HASH_BITS) - 1);
  for (let i = 0; i + 2 < n; i++) {
    const maxLen = Math.min(258, n - i);
    // Inheritance: a match of length L at distance d covering position i-1
    // is a match of length L-1 at the same distance covering position i.
    // Seeding from it keeps long repetitive stretches O(1) per position.
    let bestLen = 0;
    let bestDist = 0;
    if (i > 0 && lmax[i - 1] > 3) {
      bestLen = Math.min(lmax[i - 1] - 1, maxLen);
      bestDist = dist[i - 1];
      if (bestLen < 3) {
        bestLen = 0;
        bestDist = 0;
      }
    }
    const h = hashAt(i);
    if (bestLen < maxLen) {
      let cand = head[h];
      // The better the seed, the less of the chain is worth walking.
      let budget = maxChain;
      if (bestLen >= 128) budget = Math.min(budget, 16);
      else if (bestLen >= 32) budget = Math.min(budget, 64);
      else if (bestLen >= 16) budget = Math.min(budget, 96);
      while (cand >= 0 && budget-- > 0) {
        const d = i - cand;
        if (d > 32768) break;
        // Cheap reject: a longer match must agree at bestLen
        if (bestLen === 0 || data[cand + bestLen] === data[i + bestLen]) {
          let len = 0;
          while (len < maxLen && data[cand + len] === data[i + len]) len++;
          // Longer wins; equal length at a shorter distance also wins,
          // because distance bits are real bits.
          if (len > bestLen || (len === bestLen && len >= 3 && d < bestDist)) {
            bestLen = len;
            bestDist = d;
            if (len >= maxLen) break;
            if (bestLen >= 128) budget = Math.min(budget, 8);
            else if (bestLen >= 32) budget = Math.min(budget, 32);
          }
        }
        cand = prev[cand];
      }
    }
    if (bestLen >= 3) {
      lmax[i] = bestLen;
      dist[i] = bestDist;
    }
    prev[i] = head[h];
    head[h] = i;
  }
  return { lmax, dist };
}

// Lazy parse used to seed statistics: emit tokens as [sym] for literals and
// [257+lenSym, len, dist] triples flattened in one array with a tag stream.
// Token encoding: tokens are objects in two parallel arrays.
function lazyParse(data, lmax, dist) {
  const n = data.length;
  const tokSym = []; // literal byte, or 257..285 for a match's length symbol
  const tokLen = []; // match length (0 for literal)
  const tokDist = []; // match distance (0 for literal)
  let i = 0;
  while (i < n) {
    const cur = lmax[i];
    if (cur >= 3) {
      const next = i + 1 < n ? lmax[i + 1] : 0;
      if (next > cur) {
        tokSym.push(data[i]);
        tokLen.push(0);
        tokDist.push(0);
        i++;
        continue;
      }
      const ls = lengthSymbol(cur);
      tokSym.push(257 + ls);
      tokLen.push(cur);
      tokDist.push(dist[i]);
      i += cur;
    } else {
      tokSym.push(data[i]);
      tokLen.push(0);
      tokDist.push(0);
      i++;
    }
  }
  return { tokSym, tokLen, tokDist };
}

// Optimal parse: dynamic programming backwards over positions, priced with
// the current code lengths. Only the longest match per position is kept, but
// every shorter length at the same distance is also priced (a match of
// length L implies matches of all lengths 3..L at that distance). Match
// lengths are only tried at length-code boundaries plus the longest length,
// which keeps the inner loop small without losing the cheap wins.
const DP_LENGTHS = (() => {
  const set = new Set();
  for (let s = 0; s < 29; s++) {
    set.add(LEN_BASE[s]);
    if (s > 0) set.add(LEN_BASE[s] - 1);
  }
  set.add(258);
  return [...set].filter((l) => l >= 3 && l <= 258).sort((a, b) => a - b);
})();

const IS_DP_LENGTH = new Uint8Array(259);
for (const l of DP_LENGTHS) IS_DP_LENGTH[l] = 1;

function optimalParse(data, lmax, dist, litCost, lenCost, distCost) {
  const n = data.length;
  const cost = new Float64Array(n + 1);
  const choice = new Int32Array(n); // 0 = literal, else match length
  // Price of every match length under the current length code, once.
  const lenPrice = new Float64Array(259);
  for (let len = 3; len <= 258; len++) lenPrice[len] = lenCost[lengthSymbol(len)];
  for (let i = n - 1; i >= 0; i--) {
    let best = litCost[data[i]] + cost[i + 1];
    let bestLen = 0;
    const lm = lmax[i];
    if (lm >= 3) {
      const dCost = distCost[distSymbol(dist[i])];
      for (let ci = DP_LENGTHS.length - 1; ci >= 0; ci--) {
        const len = DP_LENGTHS[ci];
        if (len > lm) continue;
        const c = lenPrice[len] + dCost + cost[i + len];
        if (c < best) {
          best = c;
          bestLen = len;
        }
      }
      // The longest match itself may sit between boundaries.
      if (!IS_DP_LENGTH[lm]) {
        const c = lenPrice[lm] + dCost + cost[i + lm];
        if (c < best) {
          best = c;
          bestLen = lm;
        }
      }
    }
    cost[i] = best;
    choice[i] = bestLen;
  }
  const tokSym = [];
  const tokLen = [];
  const tokDist = [];
  let i = 0;
  while (i < n) {
    const len = choice[i];
    if (len >= 3) {
      tokSym.push(257 + lengthSymbol(len));
      tokLen.push(len);
      tokDist.push(dist[i]);
      i += len;
    } else {
      tokSym.push(data[i]);
      tokLen.push(0);
      tokDist.push(0);
      i++;
    }
  }
  return { tokSym, tokLen, tokDist };
}

function tokenStats(toks) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  for (let t = 0; t < toks.tokSym.length; t++) {
    litFreq[toks.tokSym[t]]++;
    if (toks.tokLen[t] >= 3) distFreq[distSymbol(toks.tokDist[t])]++;
  }
  litFreq[256] = 1; // end-of-block
  return { litFreq, distFreq };
}

// Package-merge: optimal code lengths with a hard limit, from frequencies.
function limitedLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const items = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) items.push({ w: freq[i], sym: i });
  if (items.length === 0) return lengths;
  if (items.length === 1) {
    lengths[items[0].sym] = 1;
    return lengths;
  }
  items.sort((a, b) => a.w - b.w);
  // Each level: package consecutive pairs, merge with the plain symbols.
  let level = items.map((it) => ({ w: it.w, syms: [it.sym] }));
  for (let depth = 1; depth < maxLen; depth++) {
    const packaged = [];
    for (let i = 0; i + 1 < level.length; i += 2) {
      packaged.push({ w: level[i].w + level[i + 1].w, syms: level[i].syms.concat(level[i + 1].syms) });
    }
    const merged = items.map((it) => ({ w: it.w, syms: [it.sym] })).concat(packaged);
    merged.sort((a, b) => a.w - b.w);
    level = merged;
  }
  const need = 2 * items.length - 2;
  for (let i = 0; i < Math.min(need, level.length); i++) {
    for (const s of level[i].syms) lengths[s]++;
  }
  return lengths;
}

function canonicalCodes(lengths) {
  const maxLen = Math.max(...lengths);
  const blCount = new Uint32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    if (lengths[i] > 0) codes[i] = nextCode[lengths[i]]++;
  }
  return codes;
}

function ensureTwoCodes(lengths) {
  // A deflate alphabet needs at least two codes to form a complete tree.
  let count = 0;
  let first = -1;
  for (let i = 0; i < lengths.length; i++) {
    if (lengths[i] > 0) {
      count++;
      if (first < 0) first = i;
    }
  }
  if (count === 1) {
    for (let i = 0; i < lengths.length; i++) {
      if (i !== first && lengths[i] === 0) {
        lengths[i] = 1;
        break;
      }
    }
  }
  return lengths;
}

// ---------------------------------------------------------------------------
// Deflate block emission: dynamic-Huffman and fixed-Huffman encodings of the
// same token stream; the smaller bytes win.
// ---------------------------------------------------------------------------

function emitTokens(w, toks, litCodes, litLengths, distCodes, distLengths, start = 0, end = toks.tokSym.length) {
  for (let t = start; t < end; t++) {
    const sym = toks.tokSym[t];
    w.huff(litCodes[sym], litLengths[sym]);
    const len = toks.tokLen[t];
    if (len >= 3) {
      const ls = sym - 257;
      if (LEN_EXTRA[ls] > 0) w.bits(len - LEN_BASE[ls], LEN_EXTRA[ls]);
      const ds = distSymbol(toks.tokDist[t]);
      w.huff(distCodes[ds], distLengths[ds]);
      if (DIST_EXTRA[ds] > 0) w.bits(toks.tokDist[t] - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  w.huff(litCodes[256], litLengths[256]);
}

// Plan a dynamic block header: run-length encode the code lengths and
// price the header exactly, so block choices never need a trial encoding.
function planDynamic(litLengths, distLengths) {
  // Trim trailing zero lengths for HLIT/HDIST.
  let hlit = 286;
  while (hlit > 257 && litLengths[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLengths[hdist - 1] === 0) hdist--;
  const all = [];
  for (let i = 0; i < hlit; i++) all.push(litLengths[i]);
  for (let i = 0; i < hdist; i++) all.push(distLengths[i]);
  // Run-length encode the code lengths (zlib-style greedy).
  const rleSym = [];
  const rleExtra = []; // [value, bits]
  let i = 0;
  while (i < all.length) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    i += run;
    if (v === 0) {
      while (run >= 11) {
        const take = Math.min(run, 138);
        rleSym.push(18);
        rleExtra.push([take - 11, 7]); // extra bits hold count - 11
        run -= take;
      }
      if (run >= 3) {
        rleSym.push(17);
        rleExtra.push([run - 3, 3]); // extra bits hold count - 3
        run = 0;
      }
      while (run-- > 0) {
        rleSym.push(0);
        rleExtra.push(null);
      }
    } else {
      rleSym.push(v);
      rleExtra.push(null);
      run--;
      while (run >= 3) {
        const take = Math.min(run, 6);
        rleSym.push(16);
        rleExtra.push([take - 3, 2]); // extra bits hold count - 3
        run -= take;
      }
      while (run-- > 0) {
        rleSym.push(v);
        rleExtra.push(null);
      }
    }
  }
  const clFreq = new Float64Array(19);
  for (const s of rleSym) clFreq[s]++;
  const clLengths = ensureTwoCodes(limitedLengths(clFreq, 7));
  const clCodes = canonicalCodes(clLengths);
  const ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  let hclen = 19;
  while (hclen > 4 && clLengths[ORDER[hclen - 1]] === 0) hclen--;
  let headerBits = 1 + 2 + 5 + 5 + 4 + 3 * hclen;
  for (let k = 0; k < rleSym.length; k++) {
    headerBits += clLengths[rleSym[k]] + (rleExtra[k] ? rleExtra[k][1] : 0);
  }
  return { hlit, hdist, rleSym, rleExtra, clLengths, clCodes, hclen, headerBits, ORDER };
}

function writeDynamic(w, plan, toks, litLengths, distLengths, start, end, bfinal) {
  w.bits(bfinal, 1); // BFINAL
  w.bits(2, 2); // BTYPE dynamic
  w.bits(plan.hlit - 257, 5);
  w.bits(plan.hdist - 1, 5);
  w.bits(plan.hclen - 4, 4);
  for (let k = 0; k < plan.hclen; k++) w.bits(plan.clLengths[plan.ORDER[k]], 3);
  for (let k = 0; k < plan.rleSym.length; k++) {
    const s = plan.rleSym[k];
    w.huff(plan.clCodes[s], plan.clLengths[s]);
    if (plan.rleExtra[k]) w.bits(plan.rleExtra[k][0], plan.rleExtra[k][1]);
  }
  const litCodes = canonicalCodes(litLengths);
  const distCodes = canonicalCodes(distLengths);
  emitTokens(w, toks, litCodes, litLengths, distCodes, distLengths, start, end);
}

// Exact bit count of a token range under given code lengths (incl. EOB).
function tokenBits(toks, start, end, litLengths, distLengths) {
  let bits = litLengths[256];
  for (let t = start; t < end; t++) {
    bits += litLengths[toks.tokSym[t]];
    if (toks.tokLen[t] >= 3) {
      bits += LEN_EXTRA[toks.tokSym[t] - 257];
      const ds = distSymbol(toks.tokDist[t]);
      bits += distLengths[ds] + DIST_EXTRA[ds];
    }
  }
  return bits;
}

const FIXED_LIT_LENGTHS = (() => {
  const l = new Uint8Array(288);
  for (let i = 0; i < 288; i++) l[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  return l;
})();
const FIXED_DIST_LENGTHS = new Uint8Array(30).fill(5);

function encodeFixed(w, toks, start = 0, end = toks.tokSym.length, bfinal = 1) {
  const litLengths = new Uint8Array(288);
  for (let i = 0; i < 288; i++) litLengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  const distLengths = new Uint8Array(30).fill(5);
  const litCodes = canonicalCodes(litLengths);
  const distCodes = canonicalCodes(distLengths);
  w.bits(bfinal, 1);
  w.bits(1, 2); // BTYPE fixed
  emitTokens(w, toks, litCodes, litLengths, distCodes, distLengths, start, end);
}

// Encode one token range as a single block into w, best of dynamic/fixed
// by exact bit count (no trial encodings).
function encodeBlockTo(w, toks, start, end, bfinal) {
  const { litFreq, distFreq } = tokenStatsRange(toks, start, end);
  const litLengths = ensureTwoCodes(limitedLengths(litFreq, 15));
  const distLengths = ensureTwoCodes(limitedLengths(distFreq, 15));
  const plan = planDynamic(litLengths, distLengths);
  const bitsD = plan.headerBits + tokenBits(toks, start, end, litLengths, distLengths);
  const bitsF = 3 + tokenBits(toks, start, end, FIXED_LIT_LENGTHS, FIXED_DIST_LENGTHS);
  if (bitsD <= bitsF) writeDynamic(w, plan, toks, litLengths, distLengths, start, end, bfinal);
  else encodeFixed(w, toks, start, end, bfinal);
}

function tokenStatsRange(toks, start, end) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  for (let t = start; t < end; t++) {
    litFreq[toks.tokSym[t]]++;
    if (toks.tokLen[t] >= 3) distFreq[distSymbol(toks.tokDist[t])]++;
  }
  litFreq[256] = 1;
  return { litFreq, distFreq };
}

// Choose block split points over the token stream. Screenshots are
// heterogeneous (title bars, text, photo patches), so several Huffman
// models beat one. Split candidates sit every SPLIT_STEP tokens; a small
// dynamic program trades each block's entropy estimate against a header
// penalty. Returns [0, ..., N] boundaries.
function chooseSplits(toks) {
  const N = toks.tokSym.length;
  const STEP = Math.max(1024, Math.floor(N / 256));
  const MAXBLOCKS = 6;
  const HEADER_BITS = 850;
  const points = [0];
  for (let p = STEP; p < N; p += STEP) points.push(p);
  points.push(N);
  const M = points.length;
  // Prefix frequencies over candidate points for lit (288) and dist (30).
  const preLit = new Float64Array(M * 288);
  const preDist = new Float64Array(M * 30);
  for (let pi = 1; pi < M; pi++) {
    preLit.set(preLit.subarray((pi - 1) * 288, pi * 288), pi * 288);
    preDist.set(preDist.subarray((pi - 1) * 30, pi * 30), pi * 30);
    for (let t = points[pi - 1]; t < points[pi]; t++) {
      preLit[pi * 288 + toks.tokSym[t]]++;
      if (toks.tokLen[t] >= 3) preDist[pi * 30 + distSymbol(toks.tokDist[t])]++;
    }
  }
  const blockBits = (a, b) => {
    // a, b are point indices; entropy of the range's token distribution
    let bits = HEADER_BITS;
    let total = 0;
    for (let s = 0; s < 288; s++) total += preLit[b * 288 + s] - preLit[a * 288 + s];
    if (total === 0) return Infinity;
    for (let s = 0; s < 288; s++) {
      const f = preLit[b * 288 + s] - preLit[a * 288 + s];
      if (f > 0) bits += f * -Math.log2(f / total);
      if (s >= 257 && f > 0) bits += f * LEN_EXTRA[s - 257];
    }
    let dtotal = 0;
    for (let s = 0; s < 30; s++) dtotal += preDist[b * 30 + s] - preDist[a * 30 + s];
    for (let s = 0; s < 30; s++) {
      const f = preDist[b * 30 + s] - preDist[a * 30 + s];
      if (f > 0) bits += f * (-Math.log2(f / Math.max(dtotal, 1)) + DIST_EXTRA[s]);
    }
    return bits;
  };
  // dp over points with at most MAXBLOCKS blocks
  const dp = new Float64Array(M).fill(Infinity);
  const parent = new Int32Array(M).fill(-1);
  const blocksUsed = new Int32Array(M).fill(0);
  dp[0] = 0;
  for (let b = 1; b < M; b++) {
    for (let a = 0; a < b; a++) {
      if (dp[a] === Infinity || blocksUsed[a] >= MAXBLOCKS) continue;
      const c = dp[a] + blockBits(a, b);
      if (c < dp[b]) {
        dp[b] = c;
        parent[b] = a;
        blocksUsed[b] = blocksUsed[a] + 1;
      }
    }
  }
  const splits = [];
  let cur = M - 1;
  while (cur > 0) {
    splits.push(points[cur]);
    cur = parent[cur];
    if (cur < 0) return [0, N];
  }
  splits.push(0);
  return splits.reverse();
}

// Full own-deflate over the filtered bytes. dpRounds says how many
// optimal-parse iterations to run (0 = lazy parse only).
function deflateOwn(data, maxChain, dpRounds) {
  const { lmax, dist } = findMatches(data, maxChain);
  let toks = lazyParse(data, lmax, dist);
  for (let round = 0; round < dpRounds; round++) {
    const { litFreq, distFreq } = tokenStats(toks);
    // Add-one smoothing so every symbol the parse may touch has a price.
    const litLengths = ensureTwoCodes(limitedLengths(litFreq.map((f, i) => f + (i < 256 ? 1 : 0)), 15));
    const distLengths = ensureTwoCodes(limitedLengths(distFreq.map((f) => f + 1), 15));
    const litCost = new Float64Array(288);
    const lenCost = new Float64Array(29);
    const distCost = new Float64Array(30);
    for (let s = 0; s < 288; s++) litCost[s] = litLengths[s] > 0 ? litLengths[s] : 24;
    for (let s = 0; s < 29; s++) {
      const sym = 257 + s;
      lenCost[s] = (litLengths[sym] > 0 ? litLengths[sym] : 24) + LEN_EXTRA[s];
    }
    for (let s = 0; s < 30; s++) distCost[s] = (distLengths[s] > 0 ? distLengths[s] : 24) + DIST_EXTRA[s];
    toks = optimalParse(data, lmax, dist, litCost, lenCost, distCost);
  }
  const single = new BitWriter(1 << 16);
  encodeBlockTo(single, toks, 0, toks.tokSym.length, 1);
  let best = single.finish();
  // Heterogeneous streams gain from several Huffman models; try the split
  // encoding too and keep whichever is really smaller.
  if (toks.tokSym.length >= 8192) {
    const splits = chooseSplits(toks);
    if (splits.length > 2) {
      const w = new BitWriter(1 << 16);
      for (let s = 0; s + 1 < splits.length; s++) {
        encodeBlockTo(w, toks, splits[s], splits[s + 1], s + 2 === splits.length ? 1 : 0);
      }
      const splitBuf = w.finish();
      if (splitBuf.length < best.length) best = splitBuf;
    }
  }
  return best;
}

function zlibWrap(rawDeflate, data) {
  const out = Buffer.alloc(rawDeflate.length + 6);
  out[0] = 0x78;
  out[1] = 0xda;
  rawDeflate.copy(out, 2);
  out.writeUInt32BE(adler32(data), rawDeflate.length + 2);
  return out;
}

// Own deflate over one filtered stream, at a size-appropriate effort,
// returned as a complete zlib stream.
function compressOwn(filtered) {
  const n = filtered.length;
  let raw;
  if (n <= 1500000) raw = deflateOwn(filtered, 1024, 5);
  else if (n <= 2600000) raw = deflateOwn(filtered, 512, 3);
  else raw = deflateOwn(filtered, 192, 2);
  return zlibWrap(raw, filtered);
}

// ---------------------------------------------------------------------------
// PNG assembly and the main loop.
// ---------------------------------------------------------------------------

function chunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, "ascii");
  Buffer.from(data).copy(out, 8);
  out.writeUInt32BE(crc32(out, 4, 4 + data.length), 8 + data.length);
  return out;
}

function buildPng(width, height, layout, idatStream) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = layout.colourType;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const parts = [Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr)];
  if (layout.plte) parts.push(chunk("PLTE", Buffer.from(layout.plte)));
  if (layout.trns) parts.push(chunk("tRNS", Buffer.from(layout.trns)));
  parts.push(chunk("IDAT", idatStream));
  parts.push(chunk("IEND", Buffer.alloc(0)));
  return Buffer.concat(parts);
}

function squeezeOne(inputPath, outputPath) {
  const src = readFileSync(inputPath);
  const { width, height, pixels } = decodePng(src);
  const npix = width * height;
  const info = analyse(pixels, npix);
  const layouts = buildLayouts(pixels, npix, info);
  // Race every candidate layout under every filter strategy at zlib level
  // 9 (native, fast). On drawn screenshots the unfiltered stream often
  // wins outright: whole rows repeat verbatim, which LZ77 eats directly,
  // while filtering breaks those exact repeats. The winner then also
  // faces the own deflate.
  let bestLayout = null;
  let bestStream = null;
  let bestFiltered = null;
  const consider = (layout, filtered) => {
    // Variants are ranked at level 6 (fast, and the ranking carries over);
    // the winner is re-run at level 9 below.
    const stream = deflateSync(filtered, { level: 6 });
    if (bestStream === null || stream.length < bestStream.length) {
      bestLayout = layout;
      bestStream = stream;
      bestFiltered = filtered;
    }
  };
  for (const layout of layouts) {
    const fixedSet = layout.data.length > 2000000 ? [0, 2, 4] : [0, 1, 2, 4];
    for (const f of fixedSet) consider(layout, filterFixed(layout.data, width, height, layout.bpp, f));
    consider(layout, filterImage(layout.data, width, height, layout.bpp, SIGNED_TABLE));
    consider(layout, filterImage(layout.data, width, height, layout.bpp, modelTable(layout.data, width, height, layout.bpp)));
  }
  const z9 = deflateSync(bestFiltered, { level: 9 });
  if (z9.length < bestStream.length) bestStream = z9;
  const own = compressOwn(bestFiltered);
  if (own.length < bestStream.length) bestStream = own;
  const png = buildPng(width, height, bestLayout, bestStream);
  mkdirSync(join(outputPath, ".."), { recursive: true });
  writeFileSync(outputPath, png);
}

function main() {
  const ids = readdirSync(INPUT_DIR, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  for (const id of ids) {
    squeezeOne(join(INPUT_DIR, id, "image.png"), join(OUTPUT_DIR, id, "image.png"));
  }
}

main();
