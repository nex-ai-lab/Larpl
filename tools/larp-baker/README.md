# User-local DirectStorage packs

From the repository root run `git submodule update --init`. The NVIDIA
libdeflate gitlink matches Microsoft DirectStorage's GDeflate sample at
`1a68f632f0c88cb69d393b02343d0f5bddc932a7`. Build with `cargo build --release --locked`.
The standalone executable is named `larp-baker` for the converter.

Record from your local installation with `LARP_PC_DSTORAGE=1`,
`LARP_NVDS_RECORD=<new path.tsv>` and `LARP_NVTEX_RECORD=<path.jsonl>`.
Use separate files and an existing parent directory outside the repository.
Close the game before baking. Keep the original game files untouched. On Windows,
use the same machine and paths to verify the source identity. On Linux the log
paths have to resolve locally to identical archive copies. Preserve the recorded
identity and metadata in each row.

```powershell
larp-baker.exe pc-bake --request-log textures.jsonl --out textures.nvtex
larp-baker.exe pc-bake --memory --request-log reads.tsv --out nvds.pack
larp-baker.exe pc-bake --memory --bcpack-only --request-log reads.tsv --out nvds_bcpack.pack
larp-baker.exe verify-pack --pack nvds.pack --decode-check
```

`pc-bake` reads, decodes and compresses rows on every core and writes them in
log order, so a pack is byte-identical across runs and thread counts.
`--level 1..=12` sets the GDeflate level and defaults to 9. `--level 6` reproduces
the packs of the earlier single-threaded baker. `RAYON_NUM_THREADS` caps the
worker count.

`--bcpack-only` needs `--memory`. It bakes only rows whose key carries a BCPack
format and skips raw and plain-zlib rows, which the engine reads from the
archives directly. It prints `total_rows`, `bcpack_kept`, `raw_skipped`,
`zlib_skipped`, `raw_fallback` and `encode_errors`, and fails when no row is
bakeable. The three row counts add up to `total_rows`. `bcpack_kept` counts log
rows before deduplication and decoding, so it can exceed the unique requests.

`verify-pack` checks the magic, the header, every index row, the full BLAKE3
and the tile layout of every GDeflate entry, and exits non-zero on any
difference. `--decode-check` also decodes every GDeflate entry. `--index` names
an NVDS1 sidecar that is not beside the pack. Run it after every bake and after
every copy, because the engine verifies only the header and index at boot.

A new output path is required. Discard incomplete outputs after an interrupted
run. The existing `store-bake` command still emits NVTEX1. NVTEX2 consumes
the same JSONL. NVDS1 consumes one 96-digit hex key, a tab and an archive path
per line. The key is the engine's 48-byte store key including FILETIME, virtual
path hash, sizes, original offset and flags. Asset bytes are read locally.
Do not commit logs, archives, DLLs or generated packs.

Both formats begin with an eight-byte zero-padded magic, u64 count, u64 payload
end, u64 index length, and BLAKE3 over the payload, index and first 32 header
bytes in that order. Numbers are little-endian. Each row has the original
68-byte texture or 48-byte storage key, u64 pack offset and u32 stored and
decoded sizes. NVTEX2 appends its rows to the pack. NVDS1 writes the same
header and rows to the companion .index. Only NVDS1 permits raw entries, with
equal sizes. An NVDS1 row is stored raw when its stream is not smaller than the
data or the encoder fails, and `pc-bake --memory` prints the total as
`raw_fallback`. NVTEX2 rows are always GDeflate. GDeflate entries are complete
TileStreams with 64 KiB tiles. A tile the compressor cannot fit in the page
bound is written as stored blocks.
Every encoded stream is decoded and checked before writing. Empty inputs and
entries larger than 128 MiB are refused. The final mip omits trailing row
padding. The runtime rechecks the device footprint before submitting.

## Whole-archive texture packs

```powershell
larp-baker.exe verify-ttpf --game-dir <game> [--only <text or pattern>]
larp-baker.exe ttpf-bake --game-dir <game> --out-dir <packs> [--level 6] [--threads n] [--force]
larp-baker.exe verify-pack --pack <packs>\ttdb_maps.txp --decode-check
```

`verify-ttpf` reads the table and texture records of every `.ttpf` archive
under the game directory and checks each texture against its blocks: the
layout covers its bytes exactly, every region starts and ends on a block,
every level of every slice lies in one part, and every part has a D3D12
footprint. It prints `archives=N textures=N parts=N errors=0` followed by the
block counts per encoding, names each failure on stderr and exits non-zero on
any error. It does not decode blocks.

`ttpf-bake` writes one `<archive>.txp` per archive at the same relative path
under `--out-dir`. It unpacks raw, zlib, BCPack and zlib+BCPack blocks as the
title does, untiles every part to its `GetCopyableFootprints` layout,
compresses it as one GDeflate TileStream, decodes every tile back against the
source bytes, and writes textures in position order. `--batch-mib` caps the
unpacked texture bytes in flight (256 by default), and a pack is identical
for any thread count or batch size. A texture that does not fit its blocks or
a block that does not decode fails the whole archive. The pack is written to
`<archive>.txp.part`, sealed, re-verified and renamed into place. A whole pack
with the same level and source length, FILETIME and table digest is kept
unless `--force` is given. `--level` defaults to 6. `--only` matches a
substring of the relative path or, with `*` or `?`, the whole relative path
or file name, ignoring case.

`NVTXP001` is defined in `larp-formats` (`texpack.rs`). The 128-byte header
holds the magic, version, texture and unit counts, the GDeflate level, the
source identity, the payload end, the file length and the seal, a BLAKE3 over
the payload, the index and the first 96 header bytes in that order. The index
follows the payload: one 32-byte row per texture in position order (its four
record words, record index, first unit and unit count), then one 32-byte row
per unit (pack offset, stored and unpacked sizes, CRC-32 of the unpacked
bytes, slice, block entry, first level and level count). A unit is one part
of a texture, the levels of one block entry of one slice, laid out as
D3D12 copyable footprints, and fills one
`DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES_RANGE` destination of
`levels` subresources from `first + slice * mips`. `verify-pack` recognises the magic and checks the
header, the length, the full BLAKE3, every index row against its record and
the tile layout of every unit; `--decode-check` also decodes every unit and
compares its CRC-32.
