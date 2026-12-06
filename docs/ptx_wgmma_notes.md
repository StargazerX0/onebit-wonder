# PTX notes: 1-bit wgmma / mma (extracted from NVIDIA PTX ISA 9.5)

Source: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
(page title "PTX ISA 9.5 documentation", fetched 2026-12-06; whole HTML downloaded and converted
with pandoc, figures downloaded from `.../parallel-thread-execution/_images/<name>.png` and read by eye).
Text in "quote" blocks / code blocks is verbatim. Figure contents are transcribed (figures are
images in the doc; no alt text). Section numbers refer to PTX ISA 9.5.

---------------------------------------------------------------------------------------------------

## 1. wgmma.mma_async, single-bit (.b1) — section 9.7.17.5.2

### Syntax (verbatim)

```
Single bit:

    wgmma.mma_async.sync.aligned.shape.s32.b1.b1.op.popc  d, a-desc, b-desc, scale-d;

    wgmma.mma_async.sync.aligned.shape.s32.b1.b1.op.popc  d, a, b-desc, scale-d;

    .shape   = {.m64n8k256, .m64n16k256, .m64n24k256, .m64n32k256,
                .m64n48k256, .m64n64k256, .m64n80k256, .m64n96k256,
                .m64n112k256, .m64n128k256, .m64n144k256, .m64n160k256,
                .m64n176k256, .m64n192k256, .m64n208k256, .m64n224k256,
                .m64n240k256, .m64n256k256};
    .op  = {.and};
```

Example (verbatim):
```
    .reg .s32 s32d<4>;
    .reg .b32 b32a<4>;
    .reg .pred scaleD;
    .reg .b64   descA, descB;

    wgmma.mma_async.sync.aligned.m64n8k256.s32.b1.b1.and.popc
      {s32d0, s32d1, s32d2, s32d3},
      {b32a0, b32a1, b32a2, b32a3},
      descB,
      scaleD;
```

Key facts:
- Only `.and` is allowed for `.op` (NO `.xor` in wgmma, unlike mma.sync which has `.xor` and `.and`).
- Operands: `d` (N/2 `.s32` regs), then either `a-desc` (64-bit smem descriptor) or `a` (4 x `.b32`
  regs = 128 bits per thread), then `b-desc`, then `scale-d` (predicate). **No imm-scale-a/b and no
  imm-trans-a/b operands for .b1** (those exist only for f16/bf16 (scale+trans) and tf32/fp8
  (scale only)). Doc: "The transpose operation is only supported for the wgmma.mma_async variants
  with .f16/ .bf16 types on matrices accessed from shared memory using matrix descriptors." So
  .b1 A and B in smem are always K-major.
- A may be in registers (form 2) or shared memory (form 1). B must be in shared memory:
  > "The input matrix A of the warpgroup wide MMA operations can be either in registers or in the
  > shared memory. The input matrix B of the warpgroup wide MMA operations must be in the shared
  > memory." ... "When the matrices are in shared memory, their starting addresses must be aligned
  > to 16 bytes."
- `scale-d` false => D = A*B (accumulator input disabled). "The operation of the form D = A*B is
  issued when the input predicate argument scale-d is false."
- N values for .b1: 8,16,24,32, then multiples of 16 from 48 to 256 (no 40, 56, 72, ... ) — same
  set as the dense s8/u8 shapes. Accumulator table says "N = 8*i where i = {1, 2, 3, 4} = 16*i
  where i = {3, 4, ..., 15, 16}".
- Data types table (9.7.17.3): "Single-bit integer | .b1 | .s32".
- "Matrices A and B are stored in row-major and column-major format respectively." (i.e., A is MxK
  row-major = K-major; B is KxN column-major = K-major).
- Integer semantics (applies to s32 accum): "If .satfinite is not specified, the accumulated value
  is wrapped instead." (.satfinite is not in the .b1 syntax.)
- "Introduced in PTX ISA version 8.0." "Requires sm_90a." (must compile for `sm_90a`, not `sm_90`).
- The doc's prose description of the popc semantics is given only for mma/wmma (see section 4):
  "mma.and.popc computes the ... AND ... of a k-bit row of A with a k-bit column of B, then counts the
  number of set bits in the result (popc). This result is added to the corresponding element of C".
- Note: the PTX ISA does NOT state the bit order of .b1 elements inside a .b32 register or a byte
  of shared memory (e.g. "element a0 = LSB"). Must be verified empirically (see section 7).

### Supported-shapes table (9.7.17.2, verbatim row)
> Single-bit - .b1 | Dense | .m64n8k256, .m64n16k256, .m64n24k256, .m64n32k256, .m64n48k256,
> .m64n64k256, .m64n80k256, .m64n96k256, .m64n112k256, .m64n128k256, .m64n144k256, .m64n160k256,
> .m64n176k256, .m64n192k256, .m64n208k256, .m64n224k256, .m64n240k256, .m64n256k256

No sparse (.sp) variant exists for .b1 (wgmma.mma_async.sp lists only f16/bf16/tf32/e4m3/e5m2/s8/u8).

---------------------------------------------------------------------------------------------------

## 2. Register fragments for wgmma .m64nNk256 — section 9.7.17.5.1.1.4

Verbatim tables:

| .atype | Fragment | Elements (low to high) |
|---|---|---|
| .b1 | A vector expression containing four .b32 registers, with each register containing thirty two .b1 elements from matrix A. | a0, a1, a2, …, a127 |

| .dtype | Fragment | Elements (low to high) |
|---|---|---|
| .s32 | A vector expression containing N/2 number of .s32 registers. | d0, d1, d2, d3, …, dX, dY, dZ, dW where X = N/2 - 4, Y = N/2 - 3, Z = N/2 - 2, W = N/2 - 1, N = 8*i where i = {1, 2, 3, 4} = 16*i where i = {3, 4, ..., 15, 16} |

### Figure 157 (A in registers, m64nNk256) — transcribed
Labels are `(tid % 128) : fragments`. Warp w = tid/32 owns rows 16w..16w+15. Let lane = tid%32,
g = lane>>2, t = lane%4.
- a0..a31   : row 16w + g,     cols 32t .. 32t+31
- a32..a63  : row 16w + g + 8, cols 32t .. 32t+31
- a64..a95  : row 16w + g,     cols 128 + 32t .. 128 + 32t+31
- a96..a127 : row 16w + g + 8, cols 128 + 32t .. 128 + 32t+31
(i.e. register j of thread holds: row = 16w + g + 8*(j&1), cols = 128*(j>>1) + 32t + [0..31].)
This is exactly the mma.m16n8k256 A layout (Figure 103) replicated per warp over 4 x 16 rows.
(Figure column headers have a typo "32 .. 64"; should be 32..63.)

### Figure 158 (accumulator D, m64nNk256, .s32) — transcribed, WITH A CAVEAT
The figure as drawn shows, for warp w, lane = 4g + t:
- row 16w + g    : cols 0..3 are `T0:d0 T1:d0 T2:d0 T3:d0`,
  cols 4..7 are `T0:d2 T1:d2 T2:d2 T3:d2`, ..., cols N-8..N-5 `T0:dX..T3:dX`, cols N-4..N-1 `T0:dZ..T3:dZ`;
- row 16w + g + 8: same with d1, d3, ..., dY, dW.
  => as drawn: d_i at row 16w + g + 8*(i&1), col 4*(i>>1) + t.

**CAVEAT / likely doc error:** the corresponding figures for every other wgmma type (e.g. Figure for
m64nNk32 s32/f32 accumulator, `wgmma-64N32-D.png`, and k16/k8) show the standard layout:
- `T0:{d0, d1}` at row g, cols 2t, 2t+1; `{d2, d3}` at row g+8, cols 2t, 2t+1; `{d4,d5}` at row g,
  cols 8+2t, 8+2t+1; ... i.e.
  **d_i: row = 16w + g + 8*((i>>1)&1), col = 8*(i>>2) + 2t + (i&1).**
The k256 figure uses one element per column cell and the same register count (N/2), which is not
self-consistent with "8 columns per group of 4 regs" unless the layout really differs. Treat the
k256 D figure as UNVERIFIED; most likely the hardware uses the standard layout above (same as the
s8 k32 s32 accumulator; CUTLASS/CuTe use a single 64xN C layout for all GMMA ops — not verified
here for the b1 atoms). **Verify empirically with a known A/B pattern before relying on it.**

---------------------------------------------------------------------------------------------------

## 3. Shared memory matrix layout and matrix descriptor — 9.7.17.5.1.2

### Major-ness (verbatim)
> If the argument imm-trans-a / imm-trans-b of the instruction wgmma.mma_async{.sp} is 0, then
> K-major is used for matrix A / B respectively. If the value of argument imm-trans-a is 1 then
> M-major is used for matrix A. If the value of the argument imm-trans-b is 1, then N-major is used
> for matrix B.

For .b1 there is no imm-trans operand => K-major only, for both A and B.

### Swizzle atoms (verbatim)
> The matrices in the shared memory are made up of one or more "swizzle layout atom". The exact
> layout of these swizzle atoms depends on the swizzling mode, swizzle-atomicity, and the leading
> dimension.

Table 47 (swizzle atom layout in units of 128-bit elements):

| Swizzling mode | M/N-major | K-major |
|---|---|---|
| 128B | 8x8 | 8x8 |
| 64B  | 4x8 | 8x4 |
| 32B  | 2x8 | 8x2 |
| None | 1x8 | 8x1 |

> The above shapes are for elements of size 128 bits. For smaller elements sizes, the same shapes
> would get multiplied along the leading dimension by a factor of 128/sizeof_bits(Element). For
> example, 128B MN major swizzle atom would have a shape of (8*(128/32))x8 = 32x8 for tf32 tensor
> core inputs.

**Applied to .b1 (derived, T = 128/1 = 128 elements per 16 bytes):**
- The "core matrix" (no-swizzle K-major atom) = 8 rows x 16 bytes = 8 rows x 128 bits (K=128).
  One k256 instruction therefore consumes 2 core matrices along K per 8-row group (32 bytes / row).
- K-major 128B swizzle atom = 8 rows x 128 bytes = 8 rows x 1024 bits of K; 64B = 8 x 512 bits;
  32B = 8 x 256 bits (exactly one k256 step).
- (In this doc version the older "core matrix" wording is replaced by "swizzle layout atom"; the
  no-swizzle atom 8x1 (128-bit units) is the classic 8x16B core matrix.)

### Leading / stride dimension byte offset (verbatim tables; "for matrices whose element types are normalized to 128-bits")

Leading dimension byte offset (LBO):
| Major-ness | Definition |
|---|---|
| K-Major | No-Swizzling: the offset from the first column to the second columns of the 8x2 tile in the 128-bit element type normalized matrix. Swizzled layouts: not used, assumed to be 1. |
| MN-Major | Interleave: offset from the first 8 columns to the next 8 columns. Swizzled layouts: offset from the first (swizzle-byte-size/16) rows to the next (swizzle-byte-size/16) rows. |

Stride dimension byte offset (SBO):
| Major-ness | Definition |
|---|---|
| K-Major | The offset from the first 8 rows to the next 8 rows. |
| MN-Major | Interleave: offset from the first row to the next row. Swizzled layout: offset from the first 8 columns to the next 8 columns |

For .b1 K-major no-swizzle: LBO = byte distance between the core matrix holding K bits 0..127 and the
one holding K bits 128..255 (of the same 8 rows); SBO = byte distance between consecutive 8-row groups.
For K-major swizzled: LBO unused (encode 1), SBO = distance between 8-row groups (typically
8 * row_pitch, e.g. 1024 B for 128B swizzle).

### Canonical layouts (CuTe notation, verbatim)
T = 128 / sizeof-elements-in-bits (=128 for b1); m = repeats across rows; k = repeats across columns.

| Major-ness | Swizzle | Canonical layout | Swizzle functor |
|---|---|---|---|
| MN | none/interleaved | ((T,1,m),(8,k)):((1,T,SBO),(1T,LBO)) | Swizzle<0,4,3> |
| MN | 32B  | ((T,2,m),(8,k)):((1,T,LBO),(2T,SBO)) | Swizzle<1,4,3> |
| MN | 64B  | ((T,4,m),(8,k)):((1,T,LBO),(4T,SBO)) | Swizzle<2,4,3> |
| MN | 128B | ((T,8,m),(8,k)):((1,T,LBO),(8T,SBO)) | Swizzle<3,4,3> |
| K  | none/interleaved | ((8,m),(T,2)):((1T,SBO),(1,LBO)) | Swizzle<0,4,3> |
| K  | 32B  | ((8,m),(T,2)):((2T,SBO),(1,T)) | Swizzle<1,4,3> |
| K  | 64B  | ((8,m),(T,2)):((4T,SBO),(1,T)) | Swizzle<2,4,3> |
| K  | 128B | ((8,m),(T,2)):((8T,SBO),(1,T)) | Swizzle<3,4,3> |

Worked example given in the doc (K-major, no swizzle, tf32): "Exact layout : Swizzle<0,4,3> o
((8,2),(4,4)):((4,32),(1,64))", LBO = 64*sizeof(tf32), SBO = 32*sizeof(tf32), "Encoding of LBO in
descriptor (LBO) >> 4 = 16", "Encoding of SBO in descriptor (SBO) >> 4 = 8".
K-major 32B swizzle tf32: LBO "NA", "Encoding of LBO in descriptor 1 (assumed)", SBO = 64*sizeof(tf32) -> 16.

### Matrix Descriptor Format (verbatim, 9.7.17.5.1.2.2)
> Matrix descriptor specifies the properties of the matrix in shared memory that is a multiplicand
> in the matrix multiply and accumulate operation. It is a 64-bit value contained in a register with
> the following layout:

| Bit-field | Size in bits | Description |
|---|---|---|
| 13–0  | 14 | matrix-descriptor-encode(Matrix start address) |
| 29–16 | 14 | matrix-descriptor-encode (Leading dimension byte offset) |
| 45–32 | 14 | matrix-descriptor-encode (Stride dimension byte offset) |
| 51–49 | 3  | Matrix base offset. This is valid for all swizzling modes except the no-swizzle mode. |
| 63–62 | 2  | Specifies the swizzling mode to be used: 0: No swizzle; 1: 128-Byte swizzle; 2: 64-Byte swizzle; 3: 32-Byte swizzle |

```
    matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4
```
> The value of base offset is 0 when the repeating pattern of the specified swizzling mode starts as
> per the below table:
> 128-Byte swizzle: 1024-Byte boundary; 64-Byte swizzle: 512-Byte boundary; 32-Byte swizzle: 256-Byte boundary
>
> Otherwise, the base offset must be a non-zero value, computed using the following formula:
> `base offset = (pattern start addr >> 0x7) & 0x7`

Also (from instruction description): "The contents of a matrix descriptor must be same across all
the warps in the warpgroup."

---------------------------------------------------------------------------------------------------

## 4. mma.sync m16n8k256 .b1 — sections 9.7.16.5.13 / 9.7.16.5.14

### Syntax (verbatim)
```
Single bit:

    mma.sync.aligned.shape.row.col.s32.b1.b1.s32.bitOp.popc d, a, b, c;

    .bitOp = {.xor, .and}
    .shape = {.m8n8k128, .m16n8k128, .m16n8k256}
```
> For single-bit mma.sync, multiplication is replaced by a sequence of logical operations;
> specifically, mma.xor.popc and mma.and.popc computes the XOR, AND respectively of a k-bit row of A
> with a k-bit column of B, then counts the number of set bits in the result (popc). This result is
> added to the corresponding element of C and written into D.

Example (verbatim):
```
    .reg .b32 %Ra<4>, %Rb<2>, %Rc<4>, %Rd<4>;
    mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc
      {%Rd0, %Rd1, %Rd2, %Rd3},
      {%Ra0, %Ra1, %Ra2, %Ra3},
      {%Rb0, %Rb1},
      {%Rc0, %Rc1, %Rc2, %Rc3};
```
ISA notes: ".b1 ... .m8n8k128, .m16n8k128 and .m16n8k256 shapes introduced in PTX ISA version 7.0."
"Support for .and operation in single-bit mma introduced in PTX ISA version 7.1."
".b1 ... .m16n8k128 and .m16n8k256 shapes requires sm_80 or higher." ".and operation in single-bit
mma requires sm_80 or higher."

### Fragments (verbatim)
A: ".b1 | A vector expression containing four .b32 registers, with each register containing thirty
two .b1 elements from the matrix A. | a0, a1, …, a126, a127"
```
        groupID = %laneid >> 2
        threadID_in_group = %laneid % 4

        row =   groupID                                            for ai where 0 <= i < 32 || 64 <= i < 96
                groupID + 8                                        otherwise

        col =      (threadID_in_group * 32) + i                    for ai where i < 64
                   (threadID_in_group * 32) + (i & 0x1F) + 128     for ai where i >= 64
```
NOTE: the A `col` formula text for 32 <= i < 64 is inconsistent with Figure 103; the figure shows
a32..a63 at row g+8, cols 32t..32t+31, i.e. col = 32t + (i & 0x1F). Use (i & 0x1F).
So: Ra0 = row g, k 32t..32t+31; Ra1 = row g+8, same k; Ra2 = row g, k 128+32t..; Ra3 = row g+8, k 128+32t..

B: ".b1 | A vector expression containing two .b32 registers, with each register containing thirty two
.b1 elements from the matrix B. | b0, b1, …, b62, b63"
```
        row =      (threadID_in_group * 32) + (i & 0x1F)             for bi where i < 32
                   (threadID_in_group * 32) + (i & 0x1F) + 128       for bi where i >= 32

        col =      groupID
```
(B rows are the K index; Rb0 = column n=g, k 32t..32t+31; Rb1 = column g, k 128+32t..+31.)

C/D: ".s32 | A vector expression containing four .s32 registers, containing four .s32 elements from
the matrix C (or D). | c0, c1, c2, c3"
```
        row =        groupID                         for ci where i < 2
                   groupID + 8                       for ci where i >= 2

        col =  (threadID_in_group * 2) + (i & 0x1)    for ci where i = {0, 1, 2, 3}
```

wmma (for completeness): `wmma.mma.op.popc.sync.aligned.row.col.shape.s32.atype.btype.s32 d, a, b, c;`
only shape m8n8k128 for .b1; ".and operation in single-bit wmma requires sm_80 or higher."

---------------------------------------------------------------------------------------------------

## 5. wgmma.fence / commit_group / wait_group — 9.7.17.7 (verbatim syntax)

```
    wgmma.fence.sync.aligned;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned N;
```
- fence: "establishes an ordering between prior accesses to any warpgroup registers and subsequent
  accesses to the same registers by a wgmma.mma_async instruction. Only the accumulator register and
  the input registers containing the fragments of matrix A require this ordering." Must be issued
  "Before the first wgmma.mma_async operation in a warpgroup" and "Between a register access by a
  thread in the warpgroup and any wgmma.mma_async instruction that accesses the same registers ...
  except when these are accumulator register accesses across multiple wgmma.mma_async instructions of
  the same shape. In the latter case, an ordering guarantee is provided by default."
  "An async proxy fence must be used to establish an ordering between prior writes to shared memory
  matrices and subsequent reads of the same matrices in a wgmma.mma_async instruction." (i.e.
  `fence.proxy.async` after st.shared / generic writes, before wgmma reads smem; TMA writes are
  already in the async proxy.)
- commit_group: "creates a new wgmma-group per warpgroup and batches all prior wgmma.mma_async
  instructions initiated by the executing warp but not committed to any wgmma-group into the new
  wgmma-group."
- wait_group N: "wait until only N or fewer of the most recent wgmma-groups are pending and all the
  prior wgmma-groups committed by the executing threads are complete. ... Operand N is an integer
  constant." "Accessing the accumulator register or the input register containing the fragments of
  matrix A of a wgmma.mma_async instruction without first performing a wgmma.wait_group ... is
  undefined behavior."
- All: PTX ISA 8.0, "Requires sm_90a."; .sync.aligned => all threads of the warpgroup must execute it.

Overall flow (9.7.17, verbatim summary): load A/B/D into registers or smem; wgmma.fence;
fence.proxy.async; issue wgmma.mma_async; wgmma.commit_group; wgmma.wait_group.
"The completion of a wgmma.mma_async operation is followed by an implicit generic-async proxy fence."

---------------------------------------------------------------------------------------------------

## 6. Blackwell tcgen05.mma — no 1-bit kind
In PTX ISA 9.5, `tcgen05.mma` `.kind` values are: `.kind::f16, .kind::tf32, .kind::f8f6f4, .kind::i8`
and block-scaled `.kind::mxf8f6f4, .kind::mxf4, .kind::mxf4nvf4` (plus `.kind::ti16` appears in
sparse/other tcgen05 sections). There is no `.b1`/popc kind. Grepping the whole 9.5 doc for
`b1.b1`/`popc` finds only wmma, mma.sync and wgmma. So 1-bit tensor-core MMA is exposed in PTX on
sm_90a via wgmma and on sm_80+ (incl. sm_100/sm_120 presumably) only via legacy mma.sync/wmma.

---------------------------------------------------------------------------------------------------

## 7. Bit order, D layout cross-check, and open-source code / emulators

### Bit order inside bytes/registers
The PTX ISA does not specify it. Practical evidence from public code (all compile/run on sm_90a):
- xuanzhaogao/booltn `kernels/bgemm_sm90.cuh` (header comment): "Layouts (all bit-packed,
  little-endian within bytes/words): A : [batch][M][K bits] (K-major, row pitch = lda bytes,
  multiple of 16) B : [batch][N][K bits] (K-major ...)" — TMA 128B swizzle, wgmma.m64n256k256.
  https://github.com/xuanzhaogao/booltn/blob/main/kernels/bgemm_sm90.cuh
- SpectralSequences/sseq `ext/crates/fp/src/blas/cuda/matmul_b1.cu`: operands are natural u64 limbs
  ("Column c maps to limb c/64, bit c%64"), K-major, loaded by TMA with CU_TENSOR_MAP_SWIZZLE_128B,
  bit-exact vs CPU. https://github.com/SpectralSequences/sseq/blob/master/ext/crates/fp/src/blas/cuda/matmul_b1.cu
- IMPORTANT observation: for AND+popc the result is invariant under any permutation of K applied
  identically to A and B, so the exact bit order only matters if A and B are packed differently
  (e.g. A from registers built one way, B from smem another). Packing both with the same
  little-endian u32/u64 words is consistent (loostrum's interface loads A register words directly
  from the same packed int array that B comes from).
- I did NOT find a source with the literal phrase "8 bits packed in a byte, LSB first"; search of
  GitHub code/PRs for an emulator PR with that wording found nothing (uncertain whether it exists).

### Accumulator layout cross-check (resolves the Figure 158 caveat, with moderate confidence)
loostrum/wgmma_interface `include/wgmma_b1_s32.hpp` (Leon Oostrum, ASTRON; repo created 2025-03,
"C++ interface to CUDA WGMMA instructions") stores the m64nNk256 s32 accumulator as:
```
    size_t first_row = laneid / 4 + 8 * (laneid / 32);   // laneid = threadIdx.x % 128
    size_t first_col = 2 * (laneid % 4);
    for (size_t i = 0; i < N / 2; i++) {
      size_t row = first_row + 8 * ((i % 4) / 2);
      size_t col = first_col + i % 2 + 8 * (i / 4);
```
i.e. the STANDARD wgmma layout (same as k16/k32), not the one drawn in Figure 158. Its A-register
loader matches Figure 157 (`x[0]`=row g word t, `x[1]`=row g+8 word t, `x[2]`=row g word t+4,
`x[3]`=row g+8 word t+4; words are 32-bit). Its no-swizzle B layout: core matrix = 8 (N) rows x
16 B (128 bits of K), core matrices ordered N-fastest; descriptor LBO = N*16 bytes (next K core
matrix), SBO = 128 bytes (next 8 N-rows), swizzle = 0. https://github.com/loostrum/wgmma_interface
(Still recommended: a one-off unit test on the H100.)

### Emulators / simulators that model wgmma .b1
- pantheongpu/pantheonsim `src/ptx/parser.cpp`: accepts `wgmma.mma_async...m64nNk256.s32.b1.b1.and.popc`,
  comment "the integer shapes' N, and .and is the only bit operation", no sparse; `src/exec/tile_mma.cpp`
  has `mma_b1` reference using std::popcount(and ? a&b : a^b) on 32-bit words.
  https://github.com/pantheongpu/pantheonsim
- FlashGPU-Sim/FlashGPU-Sim `tests/src/wgmma/README.md`: integration test `wgmma_b1_test.cu`
  for `m64n8k256.s32.b1.b1.and.popc` (A from registers, B via descriptor) run on real Hopper vs CPU.
  https://github.com/FlashGPU-Sim/FlashGPU-Sim/tree/main/tests/src/wgmma
- AshishKumar4/nvgpu-lean (Lean formalization) names SASS `BGMMA.64xNx256.AND.POPC` for PTX
  `wgmma….s32.b1.b1.and.popc`. https://github.com/AshishKumar4/nvgpu-lean
