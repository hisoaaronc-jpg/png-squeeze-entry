# png-squeeze

A lossless PNG re-encoder for make.fun's "Squeeze screenshots into the
smallest PNG" bounty. It reads each 1280x720 RGBA screenshot from the
input directory and writes the same pixels back as the smallest valid
PNG it can produce — every channel of every pixel, including the colour
of fully transparent pixels, decodes exactly as before.

## How it works

Everything lives in `main.ts`, plain JavaScript in one file, Node
built-ins only:

1. **Decode** — own PNG parser (chunk walk, zlib inflate, all five
   unfilter modes) turns the stored input back into raw RGBA pixels.
2. **Reduce the colour model** — the pixels are analysed and re-encoded
   in the leanest lossless colour model: palette (type 3, two palette
   orderings race) when there are at most 256 distinct RGBA values,
   grey (type 0), grey+alpha (type 4), RGB (type 2, with a tRNS chunk
   when a single fully transparent colour is the only transparency),
   or RGBA (type 6) when nothing leaner is lossless.
3. **Filter** — every candidate is raced under several filter
   strategies at zlib level 6: each of the fixed filters, per-row
   adaptive filtering priced by a signed-residual cost, and per-row
   adaptive filtering priced by an entropy model of the image's own
   residuals. On drawn screenshots the unfiltered stream often wins:
   whole rows repeat verbatim, which LZ77 eats directly.
4. **Deflate** — the winning stream is compressed by an own
   optimal-parse deflate (hash-chain LZ77 with match inheritance,
   iterative dynamic-programming parsing priced with Huffman code
   lengths, package-merge length-limited codes, and block splitting
   chosen by an entropy-priced search), racing Node's zlib at level 9;
   the smaller stream is written. The output PNG holds only IHDR,
   PLTE, tRNS, IDAT and IEND chunks.

The program is deterministic — fixed work per image, no clock, no
randomness — so two runs write byte-identical files.

## Layout

- `main.ts` — the whole entry (decoder, analysis, filters, deflate,
  PNG writer).
- Runs as `node /bot/main.ts` on Node 22, reading the harness's input
  directory and writing `<id>/image.png` per instance to the output
  directory.
