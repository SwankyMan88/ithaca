#include "cuda_tier.h"
#include "common.h"
#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <future>

std::string gpu_ops_ptx();
std::string fuse_ops_ptx();
std::string iq_ptx();
std::vector<uint8_t> iq_tables_blob();
int iq_index(int gtype);
const char* iq_name(int i);

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
#define CUAPI __stdcall

static CUresult(CUAPI* cuInit)(unsigned);
static CUresult(CUAPI* cuDeviceGet)(CUdevice*, int);
static CUresult(CUAPI* cuDeviceGetCount)(int*);
static CUresult(CUAPI* cuDeviceGetName)(char*, int, CUdevice);
static CUresult(CUAPI* cuCtxCreate)(void**, unsigned, CUdevice);
static CUresult(CUAPI* cuCtxSetCurrent)(void*);
static CUresult(CUAPI* cuModuleLoadDataEx)(void**, const void*, unsigned, int*, void**);
static CUresult(CUAPI* cuModuleGetFunction)(void**, void*, const char*);
static CUresult(CUAPI* cuMemAlloc)(CUdeviceptr*, size_t);
static CUresult(CUAPI* cuMemFree)(CUdeviceptr);
static CUresult(CUAPI* cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
static CUresult(CUAPI* cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
static CUresult(CUAPI* cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, void*);
static CUresult(CUAPI* cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, void*);
static CUresult(CUAPI* cuStreamCreate)(void**, unsigned);
static CUresult(CUAPI* cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, void*);
static CUresult(CUAPI* cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, void*);
static CUresult(CUAPI* cuStreamSynchronize)(void*);
static CUresult(CUAPI* cuStreamBeginCapture)(void*, int);
static CUresult(CUAPI* cuStreamEndCapture)(void*, void**);
static CUresult(CUAPI* cuGraphInstantiateWithFlags)(void**, void*, unsigned long long);
static CUresult(CUAPI* cuGraphLaunch)(void*, void*);
static CUresult(CUAPI* cuGraphExecDestroy)(void*);
static CUresult(CUAPI* cuGraphDestroy)(void*);
static CUresult(CUAPI* cuMemGetInfo)(size_t*, size_t*);
static CUresult(CUAPI* cuCtxSynchronize)();
static CUresult(CUAPI* cuMemHostAlloc)(void**, size_t, unsigned);
static CUresult(CUAPI* cuMemFreeHost)(void*);
static CUresult(CUAPI* cuMemGetAddressRange)(CUdeviceptr*, size_t*, CUdeviceptr);
static CUresult(CUAPI* cuEventCreate)(void**, unsigned);
static CUresult(CUAPI* cuEventRecord)(void*, void*);
static CUresult(CUAPI* cuEventSynchronize)(void*);
static CUresult(CUAPI* cuStreamWaitEvent)(void*, void*, unsigned);
static CUresult(CUAPI* cuMemHostRegister)(void*, size_t, unsigned);
static CUresult(CUAPI* cuMemHostUnregister)(void*);
static CUresult(CUAPI* cuLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                       unsigned, void*, void**, void**);

// Q6 GPU blocks (kind K_Q6, from Q6_K): two blocks share a 48-byte unit [ql even 16][ql odd 16][qh even 8][qh odd 8].
// ql holds the low 4 bits like Q4 (byte j: element j in the low nibble, element j+16 in the high one); qh the top 2 bits:
// byte j of qh word t>>1 carries element 4t+j in bits s..s+1 and element 16+4t+j in bits s+2..s+3, s = (t&1)*4.
// Scales: an f16 pair per block, one per 16 elements (Q6_K's sub-block scales times d).
// Q4K GPU blocks (kind K_Q4K, from Q4_K): quants as Q4; scales as Q4_K stores them, a 20-byte record per 8 blocks:
// [d f16, dmin f16, 8 x (sc u8, m u8)]. A block's value is q * (sc * d) - m * dmin.
static std::string qk_load(const char* S, const char* blk, const char* pred, const char* sc, const char* mn, const char* h0, const char* h1,
                           const char* t0, const char* t1, const char* t2, const char* rda, const char* rdb, const char* f) {
    char b[900];
    snprintf(b, sizeof b,
        " shr.u32 %%%s,%%%s,3; mul.wide.u32 %%%s,%%%s,20; add.u64 %%%s,%%%s,%%%s; and.b32 %%%s,%%%s,7; shl.b32 %%%s,%%%s,1; cvt.u64.u32 %%%s,%%%s; add.u64 %%%s,%%%s,%%%s;\n"
        " mov.b16 %%%s,0; mov.b16 %%%s,0; mov.u32 %%%s,0; mov.u32 %%%s,0; %s ld.global.nc.v2.b16 {%%%s,%%%s},[%%%s]; %s ld.global.nc.u8 %%%s,[%%%s+4]; %s ld.global.nc.u8 %%%s,[%%%s+5];\n"
        " cvt.f32.f16 %%%s,%%%s; cvt.f32.f16 %%%s,%%%s; cvt.rn.f32.u32 %%%s,%%%s; mul.f32 %%%s,%%%s,%%%s; cvt.rn.f32.u32 %%%s,%%%s; mul.f32 %%%s,%%%s,%%%s;\n",
        t0, blk, rda, t0, rda, S, rda, t0, blk, t0, t0, rdb, t0, rdb, rda, rdb,
        h0, h1, t1, t2, pred, h0, h1, rda, pred, t1, rdb, pred, t2, rdb,
        sc, h0, mn, h1, f, t1, sc, sc, f, f, t2, mn, mn, f);
    return b;
}
// q6_load: block `blk` into w[w0..w0+3] (ql) and h[h0], h[h0+1] (qh); zero when `pred` is false.
static std::string q6_load(const char* Q, const char* blk, const char* pred, const char* w, int w0, const char* h, int h0,
                           const char* t32, const char* rda, const char* rdb) {
    char b[700];
    snprintf(b, sizeof b,
        " mov.b32 %%%s%d,0; mov.b32 %%%s%d,0; mov.b32 %%%s%d,0; mov.b32 %%%s%d,0; mov.b32 %%%s%d,0; mov.b32 %%%s%d,0;\n"
        " shr.u32 %%%s,%%%s,1; mul.wide.u32 %%%s,%%%s,48; add.u64 %%%s,%%%s,%%%s; and.b32 %%%s,%%%s,1; shl.b32 %%%s,%%%s,3; cvt.u64.u32 %%%s,%%%s; add.u64 %%%s,%%%s,%%%s;\n"
        " %s ld.global.nc.v2.u32 {%%%s%d,%%%s%d},[%%%s+32]; add.u64 %%%s,%%%s,%%%s; %s ld.global.nc.v4.u32 {%%%s%d,%%%s%d,%%%s%d,%%%s%d},[%%%s];\n",
        w, w0, w, w0 + 1, w, w0 + 2, w, w0 + 3, h, h0, h, h0 + 1,
        t32, blk, rda, t32, rda, Q, rda, t32, blk, t32, t32, rdb, t32, rda, rda, rdb,
        pred, h, h0, h, h0 + 1, rda, rda, rda, rdb, pred, w, w0, w, w0 + 1, w, w0 + 2, w, w0 + 3, rda);
    return b;
}
// q6_unpack: w[w0..w0+3] + h -> 8 signed int8x4 words w0..w0+7 (elements 0..15, then 16..31), each value q - 32.
static std::string q6_unpack(const char* w, int w0, const char* h, int h0, const char* ta, const char* tb) {
    std::string k; char b[400];
    for (int t = 0; t < 4; t++) {
        const int s = (t & 1) * 4, hh = h0 + t / 2, lo = w0 + t, hi = w0 + 4 + t;
        snprintf(b, sizeof b,
            " shr.u32 %%%s,%%%s%d,%d; and.b32 %%%s,%%%s,0x03030303; shl.b32 %%%s,%%%s,4; shr.u32 %%%s,%%%s%d,%d; and.b32 %%%s,%%%s,0x03030303; shl.b32 %%%s,%%%s,4;\n"
            " shr.u32 %%%s%d,%%%s%d,4; and.b32 %%%s%d,%%%s%d,0x0F0F0F0F; or.b32 %%%s%d,%%%s%d,%%%s; and.b32 %%%s%d,%%%s%d,0x0F0F0F0F; or.b32 %%%s%d,%%%s%d,%%%s;\n"
            " add.u32 %%%s%d,%%%s%d,0x60606060; xor.b32 %%%s%d,%%%s%d,0x80808080; add.u32 %%%s%d,%%%s%d,0x60606060; xor.b32 %%%s%d,%%%s%d,0x80808080;\n",
            ta, h, hh, s, ta, ta, ta, ta, tb, h, hh, s + 2, tb, tb, tb, tb,
            w, hi, w, lo, w, hi, w, hi, w, hi, w, hi, tb, w, lo, w, lo, w, lo, w, lo, ta,
            w, lo, w, lo, w, lo, w, lo, w, hi, w, hi, w, hi, w, hi);
        k += b;
    }
    return k;
}

// Kernels are generated as PTX text here and JIT-compiled by the driver.
// GPU weight layout (repacked at upload): [f16 scale per block, or f16 (scale, min) pair for Q4M][pad][quants, 16 B (Q4) or 32 B (Q8) per block].
// Activations are quantized to int8 blocks on the GPU first (k_quant), then rows are dotted with dp4a.
// 8 warps per CTA, one warp per output row, 8 tokens per CTA so small batches reuse each weight load.
static const int kTokTile = 8;   // tokens per CTA: draft checks (<= 8 tokens) read each weight once
static const int kRows = 4;   // output rows per warp: each activation block loaded once serves all of them
static std::string gen_kernel(const char* name, int mode, int tt = kTokTile) {   // tt: tokens per CTA
    const bool qk = mode == 4, q4 = mode == 1 || mode == 2 || qk, qm = mode == 2 || qk, q6 = mode == 3, pair = mode == 2 || q6;
    const int NW = q4 ? 4 : 8;   // weight registers per row block (packed nibbles are unpacked in place below)
    std::string k;
    char b[400];
    auto L = [&](const char* fmt, auto... a) { snprintf(b, sizeof b, fmt, a...); k += b; k += "\n"; };
    L(".visible .entry %s(.param .u64 pS, .param .u64 pQ, .param .u64 pXQ, .param .u64 pXD, .param .u64 pXS, .param .u64 pY,"
      " .param .u32 pC, .param .u32 pR, .param .u32 pN)", name);
    L("{\n .reg .pred %%p<8>; .reg .pred %%pt<8>; .reg .pred %%pr<%d>; .reg .b32 %%r<96>; .reg .b32 %%w<%d>; .reg .b32 %%x<8>; .reg .f32 %%f<16>;"
      " .reg .f32 %%sc<%d>; .reg .f32 %%mn<%d>; .reg .f32 %%a<%d>; .reg .b64 %%rd<24>; .reg .b16 %%hs<2>; .reg .b32 %%hw; .reg .b32 %%qh<%d>;", kRows, kRows * 8, kRows, kRows, tt * kRows, kRows * 2);
    k += " ld.param.u64 %rd1,[pS]; ld.param.u64 %rd2,[pQ]; ld.param.u64 %rd3,[pXQ]; ld.param.u64 %rd4,[pXD]; ld.param.u64 %rd5,[pXS]; ld.param.u64 %rd6,[pY];\n";
    k += " ld.param.u32 %r1,[pC]; ld.param.u32 %r2,[pR]; ld.param.u32 %r3,[pN];\n";
    k += " mov.u32 %r4,%tid.x; shr.u32 %r5,%r4,5; and.b32 %r6,%r4,31;\n";                         // warp, lane
    L(" mov.u32 %%r7,%%ctaid.x; mul.lo.u32 %%r7,%%r7,%d; mad.lo.u32 %%r7,%%r5,%d,%%r7;", 8 * kRows, kRows);   // first row of this warp
    k += " setp.ge.u32 %p1,%r7,%r2; @%p1 bra DONE;\n";
    k += " mov.u32 %r8,%ctaid.y; shl.b32 %r8,%r8,3;\n";                                             // first token of tile
    k += " shr.u32 %r9,%r1,5;\n";                                                                    // nb
    for (int j = 0; j < kRows; j++)
        L(" add.u32 %%r%d,%%r7,%d; setp.lt.u32 %%pr%d,%%r%d,%%r2; mul.lo.u32 %%r%d,%%r%d,%%r9;", 60 + j, j, j, 60 + j, 64 + j, 60 + j);   // row j, row*nb
    for (int t = 0; t < tt; t++) {
        L(" add.u32 %%r%d,%%r8,%d; setp.lt.u32 %%pt%d,%%r%d,%%r3; mul.lo.u32 %%r%d,%%r%d,%%r9;", 40 + t, t, t, 40 + t, 50 + t, 40 + t);
        for (int j = 0; j < kRows; j++) L(" mov.f32 %%a%d,0f00000000;", t * kRows + j);
    }
    k += " mov.u32 %r11,%r6;\n";
    k += "LOOP:\n setp.ge.u32 %p2,%r11,%r9; @%p2 bra END;\n";
    for (int j = 0; j < kRows; j++) {
        const int w0 = j * 8;
        L(" add.u32 %%r12,%%r%d,%%r11; mov.f32 %%sc%d,0f00000000; mov.f32 %%mn%d,0f00000000;", 64 + j, j, j);
        for (int i = 0; i < 8; i++) L(" mov.b32 %%w%d,0;", w0 + i);
        if (qk) { char pr[16], sc[8], mn[8]; snprintf(pr, sizeof pr, "@%%pr%d", j); snprintf(sc, sizeof sc, "sc%d", j); snprintf(mn, sizeof mn, "mn%d", j); k += qk_load("rd1", "r12", pr, sc, mn, "hs0", "hs1", "r93", "r94", "r95", "rd22", "rd23", "f15"); }
        else if (pair) L(" mul.wide.u32 %%rd7,%%r12,4; add.u64 %%rd7,%%rd1,%%rd7; mov.b32 %%hw,0; @%%pr%d ld.global.nc.b32 %%hw,[%%rd7]; mov.b32 {%%hs0,%%hs1},%%hw; cvt.f32.f16 %%sc%d,%%hs0; cvt.f32.f16 %%mn%d,%%hs1;", j, j, j);
        else L(" mul.wide.u32 %%rd7,%%r12,2; add.u64 %%rd7,%%rd1,%%rd7; mov.b16 %%hs0,0; @%%pr%d ld.global.nc.b16 %%hs0,[%%rd7]; cvt.f32.f16 %%sc%d,%%hs0;", j, j);
        if (q6) { char pr[16]; snprintf(pr, sizeof pr, "@%%pr%d", j); k += q6_load("rd2", "r12", pr, "w", w0, "qh", j * 2, "r90", "rd20", "rd21"); k += q6_unpack("w", w0, "qh", j * 2, "r91", "r92"); }
        else if (q4) L(" mul.wide.u32 %%rd8,%%r12,16; add.u64 %%rd8,%%rd2,%%rd8; @%%pr%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd8];", j, w0, w0 + 1, w0 + 2, w0 + 3);
        else L(" mul.wide.u32 %%rd8,%%r12,32; add.u64 %%rd8,%%rd2,%%rd8; @%%pr%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd8]; @%%pr%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd8+16];",
               j, w0, w0 + 1, w0 + 2, w0 + 3, j, w0 + 4, w0 + 5, w0 + 6, w0 + 7);
        if (q4)   // nibbles: w0-3 = low (elements 0..15), w4-7 = high (16..31)
            for (int i = 0; i < 4; i++) L(" shr.u32 %%w%d,%%w%d,4; and.b32 %%w%d,%%w%d,0x0F0F0F0F; and.b32 %%w%d,%%w%d,0x0F0F0F0F;", w0 + 4 + i, w0 + i, w0 + 4 + i, w0 + 4 + i, w0 + i, w0 + i);
    }
    (void)NW;
    for (int t = 0; t < tt; t++) {
        L(" @!%%pt%d bra SKIP%d;", t, t);
        L(" add.u32 %%r13,%%r%d,%%r11;", 50 + t);
        k += " mul.wide.u32 %rd9,%r13,32; add.u64 %rd9,%rd3,%rd9; ld.global.v4.u32 {%x0,%x1,%x2,%x3},[%rd9]; ld.global.v4.u32 {%x4,%x5,%x6,%x7},[%rd9+16];\n";
        k += " mul.wide.u32 %rd10,%r13,4; add.u64 %rd11,%rd4,%rd10; ld.global.f32 %f2,[%rd11]; add.u64 %rd12,%rd5,%rd10; ld.global.s32 %r14,[%rd12];\n";
        if (qm) k += " cvt.rn.f32.s32 %f10,%r14;\n";
        for (int j = 0; j < kRows; j++) {
            const int w0 = j * 8, acc = t * kRows + j;
            if (q6) {   // two 16-element halves, each with its own scale
                k += " mov.u32 %r15,0; mov.u32 %r17,0;\n";
                for (int i = 0; i < 8; i++) L(" dp4a.s32.s32 %%r%d,%%w%d,%%x%d,%%r%d;", i < 4 ? 15 : 17, w0 + i, i, i < 4 ? 15 : 17);
                L(" cvt.rn.f32.s32 %%f3,%%r15; cvt.rn.f32.s32 %%f4,%%r17; mul.f32 %%f3,%%f3,%%sc%d; fma.rn.f32 %%f3,%%f4,%%mn%d,%%f3; fma.rn.f32 %%a%d,%%f3,%%f2,%%a%d;", j, j, acc, acc);
                continue;
            }
            k += " mov.u32 %r15,0;\n";
            for (int i = 0; i < 8; i++) L(" dp4a.%s.s32 %%r15,%%w%d,%%x%d,%%r15;", q4 ? "u32" : "s32", w0 + i, i);
            if (qm) L(" cvt.rn.f32.s32 %%f3,%%r15; mul.f32 %%f3,%%f3,%%sc%d; mul.f32 %%f4,%%f10,%%mn%d; sub.f32 %%f3,%%f3,%%f4; fma.rn.f32 %%a%d,%%f3,%%f2,%%a%d;", j, j, acc, acc);
            else {
                if (q4) k += " mad.lo.s32 %r15,%r14,-8,%r15;\n";
                L(" cvt.rn.f32.s32 %%f3,%%r15; mul.f32 %%f3,%%f3,%%f2; fma.rn.f32 %%a%d,%%f3,%%sc%d,%%a%d;", acc, j, acc);
            }
        }
        L("SKIP%d:", t);
    }
    k += " add.u32 %r11,%r11,32; bra LOOP;\nEND:\n";
    for (int t = 0; t < tt; t++)
        for (int j = 0; j < kRows; j++)
            for (int o = 16; o >= 1; o /= 2) L(" shfl.sync.bfly.b32 %%f8,%%a%d,%d,31,0xffffffff; add.f32 %%a%d,%%a%d,%%f8;", t * kRows + j, o, t * kRows + j, t * kRows + j);
    k += " setp.ne.u32 %p3,%r6,0; @%p3 bra DONE;\n";
    for (int t = 0; t < tt; t++)
        for (int j = 0; j < kRows; j++)
            L(" and.pred %%p4,%%pt%d,%%pr%d; @%%p4 mad.lo.u32 %%r16,%%r%d,%%r2,%%r%d; @%%p4 mul.wide.u32 %%rd13,%%r16,4; @%%p4 add.u64 %%rd13,%%rd6,%%rd13; @%%p4 st.global.f32 [%%rd13],%%a%d;",
              t, j, 40 + t, 60 + j, t * kRows + j);
    k += "DONE:\n ret;\n}\n";
    return k;
}

// Single-token matvec (decode). Memory-bound, so each lane issues the loads for U blocks of all R rows
// before using any of them; R rows per warp share each activation block.
static const int kMv1Unroll = 2;
// var 0: y = W x. var 1: up to three matrices of one kind in one launch (q, k, v): CTAs [0, B1) do the first,
// [B1, B2) the second, [B2, ..) the third. var 2 (R = 8): gate and up together, 4 rows of each per warp, so a CTA
// makes 32 outputs act(gate) * up, stored as floats and quantized straight into the int8 input of the down projection.
// Every row is summed in the same order in all variants.
static std::string gen_mv1(const char* name, int mode, int R, int var = 0) {   // R: rows per warp (1 for small matrices, so there are enough CTAs)
    const bool qk = mode == 4, q4 = mode == 1 || mode == 2 || qk, qm = mode == 2 || qk, q6 = mode == 3, pair = mode == 2 || q6;
    const bool glu = var == 2;
    const int U = glu ? 1 : kMv1Unroll, RW = glu ? R / 2 : R;   // RW: output rows per warp
    std::string k;
    char b[400];
    auto L = [&](const char* fmt, auto... a) { snprintf(b, sizeof b, fmt, a...); k += b; k += "\n"; };
    L(".visible .entry %s(.param .u64 pS, .param .u64 pQ, .param .u64 pXQ, .param .u64 pXD, .param .u64 pXS, .param .u64 pY,"
      " .param .u32 pC, .param .u32 pR, .param .u32 pN%s)", name,
      var == 1 ? ", .param .u64 pS1, .param .u64 pQ1, .param .u64 pY1, .param .u32 pR1, .param .u64 pS2, .param .u64 pQ2, .param .u64 pY2, .param .u32 pR2, .param .u32 pB1, .param .u32 pB2"
      : glu ? ", .param .u64 pS2, .param .u64 pQ2, .param .u64 pYQ, .param .u64 pYD, .param .u64 pYS, .param .u32 pAct" : "");
    L("{\n .reg .pred %%p<8>; .reg .pred %%pu<%d>; .reg .pred %%pr<%d>; .reg .pred %%pw<%d>; .reg .b32 %%r<32>; .reg .b32 %%ro<%d>; .reg .b32 %%w<%d>; .reg .b32 %%x<%d>;",
      U, R, U * R, R, U * R * 8, U * 8);
    L(" .reg .b32 %%xs<%d>; .reg .f32 %%xd<%d>; .reg .f32 %%xf<%d>; .reg .f32 %%sc<%d>; .reg .f32 %%mn<%d>; .reg .f32 %%a<%d>; .reg .f32 %%f<8>; .reg .b64 %%rd<24>; .reg .b16 %%hs<2>; .reg .b32 %%hw; .reg .b32 %%qh<%d>;",
      U, U, U, U * R, U * R, R, U * R * 2);
    k += " ld.param.u64 %rd1,[pS]; ld.param.u64 %rd2,[pQ]; ld.param.u64 %rd3,[pXQ]; ld.param.u64 %rd4,[pXD]; ld.param.u64 %rd5,[pXS]; ld.param.u64 %rd6,[pY];\n";
    k += " ld.param.u32 %r1,[pC]; ld.param.u32 %r2,[pR];\n";
    k += " mov.u32 %r4,%tid.x; shr.u32 %r5,%r4,5; and.b32 %r6,%r4,31;\n";   // warp, lane
    k += " mov.u32 %r7,%ctaid.x;\n";
    if (var == 1) {   // pick this CTA's matrix
        k += " mov.u32 %r29,%r7; ld.param.u32 %r26,[pB1]; ld.param.u32 %r27,[pB2]; setp.ge.u32 %p4,%r29,%r26; setp.ge.u32 %p5,%r29,%r27;\n"
             " ld.param.u64 %rd15,[pS1]; ld.param.u64 %rd16,[pQ1]; ld.param.u64 %rd17,[pY1]; ld.param.u32 %r28,[pR1];\n"
             " @%p4 mov.u64 %rd1,%rd15; @%p4 mov.u64 %rd2,%rd16; @%p4 mov.u64 %rd6,%rd17; @%p4 mov.u32 %r2,%r28; @%p4 sub.u32 %r7,%r29,%r26;\n"
             " ld.param.u64 %rd15,[pS2]; ld.param.u64 %rd16,[pQ2]; ld.param.u64 %rd17,[pY2]; ld.param.u32 %r28,[pR2];\n"
             " @%p5 mov.u64 %rd1,%rd15; @%p5 mov.u64 %rd2,%rd16; @%p5 mov.u64 %rd6,%rd17; @%p5 mov.u32 %r2,%r28; @%p5 sub.u32 %r7,%r29,%r27;\n";
    }
    if (glu) k += " ld.param.u64 %rd15,[pS2]; ld.param.u64 %rd16,[pQ2];\n";
    L(" mul.lo.u32 %%r7,%%r7,%d; mad.lo.u32 %%r7,%%r5,%d,%%r7;", 8 * RW, RW);   // first row of this warp
    if (!glu) k += " setp.ge.u32 %p1,%r7,%r2; @%p1 bra DONE;\n";
    k += " shr.u32 %r9,%r1,5;\n";   // nb
    for (int j = 0; j < R; j++)
        L(" add.u32 %%r10,%%r7,%d; setp.lt.u32 %%pr%d,%%r10,%%r2; mul.lo.u32 %%ro%d,%%r10,%%r9; mov.f32 %%a%d,0f00000000;", j % RW, j, j, j);
    k += " mov.u32 %r11,%r6;\nLOOP:\n setp.ge.u32 %p2,%r11,%r9; @%p2 bra END;\n";
    for (int u = 0; u < U; u++) {   // issue every load of this step
        L(" add.u32 %%r12,%%r11,%d; setp.lt.u32 %%pu%d,%%r12,%%r9;", u * 32, u);
        for (int i = 0; i < 8; i++) L(" mov.b32 %%x%d,0;", u * 8 + i);
        L(" mov.f32 %%xd%d,0f00000000; mov.b32 %%xs%d,0;", u, u);
        L(" mul.wide.u32 %%rd7,%%r12,32; add.u64 %%rd7,%%rd3,%%rd7; @%%pu%d ld.global.nc.v4.u32 {%%x%d,%%x%d,%%x%d,%%x%d},[%%rd7]; @%%pu%d ld.global.nc.v4.u32 {%%x%d,%%x%d,%%x%d,%%x%d},[%%rd7+16];",
          u, u * 8, u * 8 + 1, u * 8 + 2, u * 8 + 3, u, u * 8 + 4, u * 8 + 5, u * 8 + 6, u * 8 + 7);
        L(" mul.wide.u32 %%rd8,%%r12,4; add.u64 %%rd9,%%rd4,%%rd8; @%%pu%d ld.global.nc.f32 %%xd%d,[%%rd9]; add.u64 %%rd9,%%rd5,%%rd8; @%%pu%d ld.global.nc.s32 %%xs%d,[%%rd9];", u, u, u, u);
        for (int j = 0; j < R; j++) {
            const int s = u * R + j, w0 = s * 8;
            const char* SB = glu && j >= RW ? "rd15" : "rd1";
            const char* QB = glu && j >= RW ? "rd16" : "rd2";
            L(" and.pred %%pw%d,%%pu%d,%%pr%d; add.u32 %%r13,%%ro%d,%%r12; mov.f32 %%sc%d,0f00000000; mov.f32 %%mn%d,0f00000000;", s, u, j, j, s, s);
            for (int i = 0; i < 8; i++) L(" mov.b32 %%w%d,0;", w0 + i);
            if (qk) { char pr[16], sc[8], mn[8]; snprintf(pr, sizeof pr, "@%%pw%d", s); snprintf(sc, sizeof sc, "sc%d", s); snprintf(mn, sizeof mn, "mn%d", s); k += qk_load(SB, "r13", pr, sc, mn, "hs0", "hs1", "r23", "r24", "r25", "rd13", "rd14", "f7"); }
            else if (pair) L(" mul.wide.u32 %%rd10,%%r13,4; add.u64 %%rd10,%%%s,%%rd10; mov.b32 %%hw,0; @%%pw%d ld.global.nc.b32 %%hw,[%%rd10]; mov.b32 {%%hs0,%%hs1},%%hw; cvt.f32.f16 %%sc%d,%%hs0; cvt.f32.f16 %%mn%d,%%hs1;", SB, s, s, s);
            else L(" mul.wide.u32 %%rd10,%%r13,2; add.u64 %%rd10,%%%s,%%rd10; mov.b16 %%hs0,0; @%%pw%d ld.global.nc.b16 %%hs0,[%%rd10]; cvt.f32.f16 %%sc%d,%%hs0;", SB, s, s);
            if (q6) { char pr[16]; snprintf(pr, sizeof pr, "@%%pw%d", s); k += q6_load(QB, "r13", pr, "w", w0, "qh", s * 2, "r20", "rd13", "rd14"); }
            else if (q4) L(" mul.wide.u32 %%rd11,%%r13,16; add.u64 %%rd11,%%%s,%%rd11; @%%pw%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd11];", QB, s, w0, w0 + 1, w0 + 2, w0 + 3);
            else L(" mul.wide.u32 %%rd11,%%r13,32; add.u64 %%rd11,%%%s,%%rd11; @%%pw%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd11]; @%%pw%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd11+16];",
                   QB, s, w0, w0 + 1, w0 + 2, w0 + 3, s, w0 + 4, w0 + 5, w0 + 6, w0 + 7);
        }
    }
    for (int u = 0; u < U; u++) {   // then use them
        if (qm) L(" cvt.rn.f32.s32 %%xf%d,%%xs%d;", u, u);
        for (int j = 0; j < R; j++) {
            const int s = u * R + j, w0 = s * 8;
            if (q4)   // nibbles: w0-3 = low (elements 0..15), w4-7 = high (16..31)
                for (int i = 0; i < 4; i++) L(" shr.u32 %%w%d,%%w%d,4; and.b32 %%w%d,%%w%d,0x0F0F0F0F; and.b32 %%w%d,%%w%d,0x0F0F0F0F;", w0 + 4 + i, w0 + i, w0 + 4 + i, w0 + 4 + i, w0 + i, w0 + i);
            if (q6) {   // two 16-element halves, each with its own scale
                k += q6_unpack("w", w0, "qh", s * 2, "r21", "r22");
                k += " mov.u32 %r15,0; mov.u32 %r17,0;\n";
                for (int i = 0; i < 8; i++) L(" dp4a.s32.s32 %%r%d,%%w%d,%%x%d,%%r%d;", i < 4 ? 15 : 17, w0 + i, u * 8 + i, i < 4 ? 15 : 17);
                L(" cvt.rn.f32.s32 %%f3,%%r15; cvt.rn.f32.s32 %%f4,%%r17; mul.f32 %%f3,%%f3,%%sc%d; fma.rn.f32 %%f3,%%f4,%%mn%d,%%f3; fma.rn.f32 %%a%d,%%f3,%%xd%d,%%a%d;", s, s, j, u, j);
                continue;
            }
            k += " mov.u32 %r15,0;\n";
            for (int i = 0; i < 8; i++) L(" dp4a.%s.s32 %%r15,%%w%d,%%x%d,%%r15;", q4 ? "u32" : "s32", w0 + i, u * 8 + i);
            if (qm) L(" cvt.rn.f32.s32 %%f3,%%r15; mul.f32 %%f3,%%f3,%%sc%d; mul.f32 %%f4,%%xf%d,%%mn%d; sub.f32 %%f3,%%f3,%%f4; fma.rn.f32 %%a%d,%%f3,%%xd%d,%%a%d;", s, u, s, j, u, j);
            else {
                if (q4) L(" mad.lo.s32 %%r15,%%xs%d,-8,%%r15;", u);
                L(" cvt.rn.f32.s32 %%f3,%%r15; mul.f32 %%f3,%%f3,%%xd%d; fma.rn.f32 %%a%d,%%f3,%%sc%d,%%a%d;", u, j, s, j);
            }
        }
    }
    L(" add.u32 %%r11,%%r11,%d; bra LOOP;\nEND:", 32 * U);
    for (int j = 0; j < R; j++)
        for (int o = 16; o >= 1; o /= 2) L(" shfl.sync.bfly.b32 %%f5,%%a%d,%d,31,0xffffffff; add.f32 %%a%d,%%a%d,%%f5;", j, o, j, j);
    if (!glu) {
        k += " setp.ne.u32 %p3,%r6,0; @%p3 bra DONE;\n";
        for (int j = 0; j < R; j++)
            L(" add.u32 %%r16,%%r7,%d; mul.wide.u32 %%rd12,%%r16,4; add.u64 %%rd12,%%rd6,%%rd12; @%%pr%d st.global.f32 [%%rd12],%%a%d;", j, j, j);
        k += "DONE:\n ret;\n}\n";
        return k;
    }
    // glu epilogue: act(gate) * up exactly as k_silu / k_gelu compute it, then k_quant over the CTA's 32 rows
    k += " .reg .f32 %qa,%qt,%qd,%qr,%qv; .reg .pred %qp; .reg .b32 %qi,%qs,%qu; .reg .f32 %g<8>;\n"
         " .shared .align 4 .f32 gsh[32];\n"
         " ld.param.u32 %r26,[pAct]; setp.ne.u32 %p4,%r26,0; setp.eq.u32 %p3,%r6,0;\n";
    for (int j = 0; j < RW; j++) {
        L(" mov.f32 %%g2,%%a%d; mov.f32 %%g3,%%a%d; @%%p4 bra GE%d;", j, j + RW, j);
        L(" mul.f32 %%g4,%%g2,0fBFB8AA3B; ex2.approx.f32 %%g4,%%g4; add.f32 %%g4,%%g4,0f3F800000; div.approx.f32 %%g5,%%g2,%%g4; mul.f32 %%g5,%%g5,%%g3; bra GD%d;\nGE%d:", j, j);
        L(" mul.f32 %%g6,%%g2,%%g2; mul.f32 %%g6,%%g6,%%g2; fma.rn.f32 %%g6,%%g6,0f3D372713,%%g2; mul.f32 %%g6,%%g6,0f3F4C422A;");
        L(" mul.f32 %%g7,%%g6,0fC038AA3B; ex2.approx.f32 %%g7,%%g7; add.f32 %%g7,%%g7,0f3F800000; div.approx.f32 %%g7,%%g2,%%g7; mul.f32 %%g5,%%g7,%%g3;\nGD%d:", j);
        L(" mov.u64 %%rd18,gsh; mul.wide.u32 %%rd19,%%r5,%d; add.u64 %%rd18,%%rd18,%%rd19; @%%p3 st.shared.f32 [%%rd18+%d],%%g5;", RW * 4, j * 4);
    }
    k += " bar.sync 0;\n setp.ne.u32 %p5,%r5,0; @%p5 bra DONE;\n"
         " mov.u64 %rd18,gsh; mul.wide.u32 %rd19,%r6,4; add.u64 %rd18,%rd18,%rd19; ld.shared.f32 %qv,[%rd18];\n"
         " mov.u32 %r16,%ctaid.x; shl.b32 %r17,%r16,5; add.u32 %r17,%r17,%r6;\n"
         " mul.wide.u32 %rd12,%r17,4; add.u64 %rd12,%rd6,%rd12; st.global.f32 [%rd12],%qv;\n"
         " abs.f32 %qa,%qv;\n";
    for (int o = 16; o >= 1; o /= 2) L(" shfl.sync.bfly.b32 %%qt,%%qa,%d,31,0xffffffff; max.f32 %%qa,%%qa,%%qt;", o);
    k += " mul.f32 %qd,%qa,0f3C010204; setp.gt.f32 %qp,%qa,0f00000000; div.rn.f32 %qr,0f42FE0000,%qa; selp.f32 %qr,%qr,0f00000000,%qp;\n"
         " mul.f32 %qr,%qv,%qr; cvt.rni.s32.f32 %qi,%qr; mov.u32 %qs,%qi;\n";
    for (int o = 16; o >= 1; o /= 2) L(" shfl.sync.bfly.b32 %%qu,%%qs,%d,31,0xffffffff; add.s32 %%qs,%%qs,%%qu;", o);
    k += " ld.param.u64 %rd20,[pYQ]; ld.param.u64 %rd21,[pYD]; ld.param.u64 %rd22,[pYS];\n"
         " cvt.u64.u32 %rd23,%r17; add.u64 %rd23,%rd20,%rd23; st.global.s8 [%rd23],%qi;\n"
         " @!%p3 bra DONE;\n"
         " mul.wide.u32 %rd19,%r16,4; add.u64 %rd20,%rd21,%rd19; st.global.f32 [%rd20],%qd; add.u64 %rd20,%rd22,%rd19; st.global.s32 [%rd20],%qs;\n"
         "DONE:\n ret;\n}\n";
    return k;
}

// Small batches (draft checks, 2-8 tokens): gen_mv1's loads for R rows x U blocks plus the int8 blocks of all T
// tokens, all issued before anything waits on them (a warp issues in order), the weights unpacked once, then T dot
// products per row. grid = (rows / 8R, ceil(n / T)). Each row and token sums in gen_mv1's order.
static std::string gen_mvt(const char* name, int mode, int R, int T) {
    const bool qk = mode == 4, q4 = mode == 1 || mode == 2 || qk, qm = mode == 2 || qk, q6 = mode == 3, pair = mode == 2 || q6;
    const int U = T <= 4 ? kMv1Unroll : 1;
    std::string k;
    char b[400];
    auto L = [&](const char* fmt, auto... a) { snprintf(b, sizeof b, fmt, a...); k += b; k += "\n"; };
    L(".visible .entry %s(.param .u64 pS, .param .u64 pQ, .param .u64 pXQ, .param .u64 pXD, .param .u64 pXS, .param .u64 pY,"
      " .param .u32 pC, .param .u32 pR, .param .u32 pN)", name);
    L("{\n .reg .pred %%p<8>; .reg .pred %%pu<%d>; .reg .pred %%pr<%d>; .reg .pred %%pw<%d>; .reg .pred %%pt<%d>; .reg .pred %%px<%d>; .reg .b32 %%r<32>; .reg .b32 %%ro<%d>; .reg .b32 %%w<%d>; .reg .b32 %%x<%d>;",
      U, R, U * R, T, T * U, R, U * R * 8, T * U * 8);
    L(" .reg .b32 %%xs<%d>; .reg .f32 %%xd<%d>; .reg .f32 %%xf<%d>; .reg .f32 %%sc<%d>; .reg .f32 %%mn<%d>; .reg .f32 %%a<%d>; .reg .f32 %%f<8>; .reg .b64 %%rd<24>; .reg .b16 %%hs<2>; .reg .b32 %%hw; .reg .b32 %%qh<%d>; .reg .b32 %%tk<%d>;",
      T * U, T * U, T * U, U * R, U * R, R * T, U * R * 2, T);
    k += " ld.param.u64 %rd1,[pS]; ld.param.u64 %rd2,[pQ]; ld.param.u64 %rd3,[pXQ]; ld.param.u64 %rd4,[pXD]; ld.param.u64 %rd5,[pXS]; ld.param.u64 %rd6,[pY];\n";
    k += " ld.param.u32 %r1,[pC]; ld.param.u32 %r2,[pR]; ld.param.u32 %r3,[pN];\n";
    k += " mov.u32 %r4,%tid.x; shr.u32 %r5,%r4,5; and.b32 %r6,%r4,31;\n";
    L(" mov.u32 %%r7,%%ctaid.x; mul.lo.u32 %%r7,%%r7,%d; mad.lo.u32 %%r7,%%r5,%d,%%r7;", 8 * R, R);
    k += " setp.ge.u32 %p1,%r7,%r2; @%p1 bra DONE;\n shr.u32 %r9,%r1,5;\n";
    L(" mov.u32 %%r8,%%ctaid.y; mul.lo.u32 %%r8,%%r8,%d;", T);   // first token of the tile
    for (int t = 0; t < T; t++) L(" add.u32 %%r10,%%r8,%d; setp.lt.u32 %%pt%d,%%r10,%%r3; mul.lo.u32 %%tk%d,%%r10,%%r9;", t, t, t);   // token t's first block
    for (int j = 0; j < R; j++) L(" add.u32 %%r10,%%r7,%d; setp.lt.u32 %%pr%d,%%r10,%%r2; mul.lo.u32 %%ro%d,%%r10,%%r9;", j, j, j);
    for (int i = 0; i < R * T; i++) L(" mov.f32 %%a%d,0f00000000;", i);
    k += " mov.u32 %r11,%r6;\nLOOP:\n setp.ge.u32 %p2,%r11,%r9; @%p2 bra END;\n";
    for (int u = 0; u < U; u++) {   // the weights of U blocks x R rows
        L(" add.u32 %%r12,%%r11,%d; setp.lt.u32 %%pu%d,%%r12,%%r9;", u * 32, u);
        for (int j = 0; j < R; j++) {
            const int s = u * R + j, w0 = s * 8;
            L(" and.pred %%pw%d,%%pu%d,%%pr%d; add.u32 %%r13,%%ro%d,%%r12; mov.f32 %%sc%d,0f00000000; mov.f32 %%mn%d,0f00000000;", s, u, j, j, s, s);
            for (int i = 0; i < 8; i++) L(" mov.b32 %%w%d,0;", w0 + i);
            if (qk) { char pr[16], sc[8], mn[8]; snprintf(pr, sizeof pr, "@%%pw%d", s); snprintf(sc, sizeof sc, "sc%d", s); snprintf(mn, sizeof mn, "mn%d", s); k += qk_load("rd1", "r13", pr, sc, mn, "hs0", "hs1", "r23", "r24", "r25", "rd13", "rd14", "f7"); }
            else if (pair) L(" mul.wide.u32 %%rd10,%%r13,4; add.u64 %%rd10,%%rd1,%%rd10; mov.b32 %%hw,0; @%%pw%d ld.global.nc.b32 %%hw,[%%rd10]; mov.b32 {%%hs0,%%hs1},%%hw; cvt.f32.f16 %%sc%d,%%hs0; cvt.f32.f16 %%mn%d,%%hs1;", s, s, s);
            else L(" mul.wide.u32 %%rd10,%%r13,2; add.u64 %%rd10,%%rd1,%%rd10; mov.b16 %%hs0,0; @%%pw%d ld.global.nc.b16 %%hs0,[%%rd10]; cvt.f32.f16 %%sc%d,%%hs0;", s, s);
            if (q6) { char pr[16]; snprintf(pr, sizeof pr, "@%%pw%d", s); k += q6_load("rd2", "r13", pr, "w", w0, "qh", s * 2, "r20", "rd13", "rd14"); }
            else if (q4) L(" mul.wide.u32 %%rd11,%%r13,16; add.u64 %%rd11,%%rd2,%%rd11; @%%pw%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd11];", s, w0, w0 + 1, w0 + 2, w0 + 3);
            else L(" mul.wide.u32 %%rd11,%%r13,32; add.u64 %%rd11,%%rd2,%%rd11; @%%pw%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd11]; @%%pw%d ld.global.nc.v4.u32 {%%w%d,%%w%d,%%w%d,%%w%d},[%%rd11+16];",
                   s, w0, w0 + 1, w0 + 2, w0 + 3, s, w0 + 4, w0 + 5, w0 + 6, w0 + 7);
        }
    }
    for (int t = 0; t < T; t++)   // every token's blocks too, before anything waits
        for (int u = 0; u < U; u++) {
            const int v = t * U + u;
            L(" add.u32 %%r12,%%r11,%d; add.u32 %%r14,%%tk%d,%%r12; and.pred %%px%d,%%pu%d,%%pt%d;", u * 32, t, v, u, t);
            for (int i = 0; i < 8; i++) L(" mov.b32 %%x%d,0;", v * 8 + i);
            L(" mov.f32 %%xd%d,0f00000000; mov.b32 %%xs%d,0;", v, v);
            L(" mul.wide.u32 %%rd7,%%r14,32; add.u64 %%rd7,%%rd3,%%rd7; @%%px%d ld.global.nc.v4.u32 {%%x%d,%%x%d,%%x%d,%%x%d},[%%rd7]; @%%px%d ld.global.nc.v4.u32 {%%x%d,%%x%d,%%x%d,%%x%d},[%%rd7+16];",
              v, v * 8, v * 8 + 1, v * 8 + 2, v * 8 + 3, v, v * 8 + 4, v * 8 + 5, v * 8 + 6, v * 8 + 7);
            L(" mul.wide.u32 %%rd8,%%r14,4; add.u64 %%rd9,%%rd4,%%rd8; @%%px%d ld.global.nc.f32 %%xd%d,[%%rd9]; add.u64 %%rd9,%%rd5,%%rd8; @%%px%d ld.global.nc.s32 %%xs%d,[%%rd9];", v, v, v, v);
        }
    for (int u = 0; u < U; u++)   // unpack once for every token
        for (int j = 0; j < R; j++) {
            const int s = u * R + j, w0 = s * 8;
            if (q4) for (int i = 0; i < 4; i++) L(" shr.u32 %%w%d,%%w%d,4; and.b32 %%w%d,%%w%d,0x0F0F0F0F; and.b32 %%w%d,%%w%d,0x0F0F0F0F;", w0 + 4 + i, w0 + i, w0 + 4 + i, w0 + 4 + i, w0 + i, w0 + i);
            if (q6) k += q6_unpack("w", w0, "qh", s * 2, "r21", "r22");
        }
    for (int t = 0; t < T; t++) {
        L(" @!%%pt%d bra TS%d;", t, t);
        for (int u = 0; u < U; u++) {
            const int v = t * U + u;
            if (qm) L(" cvt.rn.f32.s32 %%xf%d,%%xs%d;", v, v);
            for (int j = 0; j < R; j++) {
                const int s = u * R + j, w0 = s * 8, A = t * R + j;
                if (q6) {
                    k += " mov.u32 %r15,0; mov.u32 %r17,0;\n";
                    for (int i = 0; i < 8; i++) L(" dp4a.s32.s32 %%r%d,%%w%d,%%x%d,%%r%d;", i < 4 ? 15 : 17, w0 + i, v * 8 + i, i < 4 ? 15 : 17);
                    L(" cvt.rn.f32.s32 %%f3,%%r15; cvt.rn.f32.s32 %%f4,%%r17; mul.f32 %%f3,%%f3,%%sc%d; fma.rn.f32 %%f3,%%f4,%%mn%d,%%f3; fma.rn.f32 %%a%d,%%f3,%%xd%d,%%a%d;", s, s, A, v, A);
                    continue;
                }
                k += " mov.u32 %r15,0;\n";
                for (int i = 0; i < 8; i++) L(" dp4a.%s.s32 %%r15,%%w%d,%%x%d,%%r15;", q4 ? "u32" : "s32", w0 + i, v * 8 + i);
                if (qm) L(" cvt.rn.f32.s32 %%f3,%%r15; mul.f32 %%f3,%%f3,%%sc%d; mul.f32 %%f4,%%xf%d,%%mn%d; sub.f32 %%f3,%%f3,%%f4; fma.rn.f32 %%a%d,%%f3,%%xd%d,%%a%d;", s, v, s, A, v, A);
                else {
                    if (q4) L(" mad.lo.s32 %%r15,%%xs%d,-8,%%r15;", v);
                    L(" cvt.rn.f32.s32 %%f3,%%r15; mul.f32 %%f3,%%f3,%%xd%d; fma.rn.f32 %%a%d,%%f3,%%sc%d,%%a%d;", v, A, s, A);
                }
            }
        }
        L("TS%d:", t);
    }
    L(" add.u32 %%r11,%%r11,%d; bra LOOP;\nEND:", 32 * U);
    for (int i = 0; i < R * T; i++)
        for (int o = 16; o >= 1; o /= 2) L(" shfl.sync.bfly.b32 %%f5,%%a%d,%d,31,0xffffffff; add.f32 %%a%d,%%a%d,%%f5;", i, o, i, i);
    k += " setp.ne.u32 %p3,%r6,0; @%p3 bra DONE;\n";
    for (int t = 0; t < T; t++)
        for (int j = 0; j < R; j++)
            L(" and.pred %%p4,%%pt%d,%%pr%d; add.u32 %%r16,%%r8,%d; add.u32 %%r17,%%r7,%d; mad.lo.u32 %%r16,%%r16,%%r2,%%r17; mul.wide.u32 %%rd12,%%r16,4; add.u64 %%rd12,%%rd6,%%rd12; @%%p4 st.global.f32 [%%rd12],%%a%d;",
              t, j, t, j, t * R + j);
    k += "DONE:\n ret;\n}\n";
    return k;
}

// ---- weight converters: raw GGUF blocks (on the GPU) -> the matmul layout. One warp per output block of 32.
// modes: 0 Q4_0, 1 Q8_0, 2 Q4_K (-> Q4M, exact), 3 Q6_K, 4 Q5_K, 5 F16, 6 BF16, 7 F32 (3..7 -> Q8),
//        8 Q4_1 (-> Q4M, exact), 9 Q5_0, 10 Q5_1 (-> Q8)
static const char* kCvNames[11] = {"cv_q4_0", "cv_q8_0", "cv_q4_k", "cv_q6_k", "cv_q5_k", "cv_f16", "cv_bf16", "cv_f32", "cv_q4_1", "cv_q5_0", "cv_q5_1"};
static std::string gen_cv(int mode) {
    std::string k; char b[400];
    auto L = [&](const char* fmt, auto... a) { snprintf(b, sizeof b, fmt, a...); k += b; k += "\n"; };
    L(".visible .entry %s(.param .u64 pSrc, .param .u64 pS, .param .u64 pQ, .param .u64 pM, .param .u32 pN, .param .u32 pB0)", kCvNames[mode]);
    k += "{\n .reg .pred %p<8>; .reg .b32 %r<64>; .reg .b64 %rd<32>; .reg .f32 %f<32>; .reg .b16 %h<8>;\n";
    k += " ld.param.u64 %rd1,[pSrc]; ld.param.u64 %rd2,[pS]; ld.param.u64 %rd3,[pQ]; ld.param.u64 %rd4,[pM]; ld.param.u32 %r1,[pN]; ld.param.u32 %r2,[pB0];\n";
    k += " mov.u32 %r3,%tid.x; shr.u32 %r4,%r3,5; and.b32 %r5,%r3,31;\n";
    k += " mov.u32 %r6,%ctaid.x; shl.b32 %r6,%r6,3; add.u32 %r6,%r6,%r4; setp.ge.u32 %p1,%r6,%r1; @%p1 bra DONE;\n";
    k += " add.u32 %r7,%r6,%r2; setp.eq.u32 %p2,%r5,0; cvt.u64.u32 %rd30,%r5;\n";   // global block, lane 0, lane (64-bit)
    k += " mul.wide.u32 %rd5,%r7,2; add.u64 %rd5,%rd2,%rd5;\n";                       // &S[gb] (f16)
    auto kscale = [&](const char* base) {   // Q4_K/Q5_K 6-bit scale and min of sub-block j (%r21) -> %r24 sc, %r25 m
        L(" add.u64 %%rd10,%s,4; and.b32 %%r22,%%r21,3; cvt.u64.u32 %%rd11,%%r21; add.u64 %%rd12,%%rd10,%%rd11; ld.global.u8 %%r26,[%%rd12]; ld.global.u8 %%r27,[%%rd12+4];", base);
        k += " cvt.u64.u32 %rd13,%r22; add.u64 %rd13,%rd10,%rd13; ld.global.u8 %r28,[%rd13];\n";   // s[j], s[j+4], s[j&3]
        k += " and.b32 %r24,%r26,63; and.b32 %r25,%r27,63;\n";
        k += " and.b32 %r29,%r27,15; shr.u32 %r30,%r28,6; shl.b32 %r30,%r30,4; or.b32 %r29,%r29,%r30;\n";
        k += " shr.u32 %r31,%r27,4; shr.u32 %r32,%r26,6; shl.b32 %r32,%r32,4; or.b32 %r31,%r31,%r32;\n";
        k += " setp.ge.u32 %p3,%r21,4; selp.b32 %r24,%r29,%r24,%p3; selp.b32 %r25,%r31,%r25,%p3;\n";
    };
    if (mode == 0 || mode == 1) {
        int sz = mode == 0 ? 18 : 34, nq = mode == 0 ? 16 : 32;
        L(" mul.wide.u32 %%rd6,%%r6,%d; add.u64 %%rd6,%%rd1,%%rd6;", sz);
        L(" setp.lt.u32 %%p3,%%r5,%d; @!%%p3 bra NOQ; add.u64 %%rd7,%%rd6,%%rd30; ld.global.u8 %%r8,[%%rd7+2];", nq);
        L(" mul.wide.u32 %%rd8,%%r7,%d; add.u64 %%rd8,%%rd3,%%rd8; add.u64 %%rd8,%%rd8,%%rd30; st.global.u8 [%%rd8],%%r8;", nq);
        k += "NOQ:\n @!%p2 bra DONE; ld.global.b16 %h1,[%rd6]; st.global.b16 [%rd5],%h1;\n";
    } else if (mode == 8) {   // Q4_1: value = d*q + m  ->  S = d, M = -m
        k += " mul.wide.u32 %rd6,%r6,20; add.u64 %rd6,%rd1,%rd6;\n";
        k += " setp.lt.u32 %p3,%r5,16; @!%p3 bra NOQ; add.u64 %rd7,%rd6,%rd30; ld.global.u8 %r8,[%rd7+4];\n";
        k += " mul.wide.u32 %rd8,%r7,16; add.u64 %rd8,%rd3,%rd8; add.u64 %rd8,%rd8,%rd30; st.global.u8 [%rd8],%r8;\n";
        k += "NOQ:\n @!%p2 bra DONE; ld.global.b16 %h1,[%rd6]; cvt.f32.f16 %f1,%h1; ld.global.b16 %h2,[%rd6+2]; cvt.f32.f16 %f2,%h2; neg.f32 %f2,%f2;\n";
        k += " cvt.rn.f16.f32 %h3,%f1; cvt.rn.f16.f32 %h4,%f2; mul.wide.u32 %rd9,%r7,4; add.u64 %rd9,%rd2,%rd9; st.global.v2.b16 [%rd9],{%h3,%h4};\n";
    } else if (mode == 2) {
        k += " shr.u32 %r20,%r6,3; and.b32 %r21,%r6,7; mul.wide.u32 %rd6,%r20,144; add.u64 %rd6,%rd1,%rd6;\n";
        k += " shr.u32 %r9,%r21,1; shl.b32 %r9,%r9,5; add.u32 %r9,%r9,%r5; cvt.u64.u32 %rd7,%r9; add.u64 %rd7,%rd6,%rd7; ld.global.u8 %r10,[%rd7+16];\n";
        k += " and.b32 %r11,%r21,1; shl.b32 %r11,%r11,2; shr.u32 %r10,%r10,%r11; and.b32 %r10,%r10,15;\n";
        k += " shfl.sync.down.b32 %r12,%r10,16,31,0xffffffff; shl.b32 %r12,%r12,4; or.b32 %r12,%r12,%r10;\n";
        k += " setp.lt.u32 %p3,%r5,16; @!%p3 bra NOQ; mul.wide.u32 %rd8,%r7,16; add.u64 %rd8,%rd3,%rd8; add.u64 %rd8,%rd8,%rd30; st.global.u8 [%rd8],%r12;\n";
        k += "NOQ:\n @!%p2 bra DONE;\n";
        kscale("%rd6");
        k += " ld.global.b16 %h1,[%rd6]; cvt.f32.f16 %f1,%h1; ld.global.b16 %h2,[%rd6+2]; cvt.f32.f16 %f2,%h2;\n";
        k += " shr.u32 %r33,%r7,3; mul.wide.u32 %rd9,%r33,20; add.u64 %rd9,%rd2,%rd9; setp.eq.u32 %p5,%r21,0; @%p5 st.global.v2.b16 [%rd9],{%h1,%h2};\n";
        k += " shl.b32 %r34,%r21,1; cvt.u64.u32 %rd10,%r34; add.u64 %rd9,%rd9,%rd10; st.global.u8 [%rd9+4],%r24; st.global.u8 [%rd9+5],%r25;\n";
    } else {
        // compute this lane's value into %f10
        if (mode == 3) {
            k += " shr.u32 %r20,%r6,3; and.b32 %r21,%r6,7; mul.wide.u32 %rd6,%r20,210; add.u64 %rd6,%rd1,%rd6;\n";
            k += " shr.u32 %r22,%r21,2; and.b32 %r23,%r21,3;\n";                                   // n, quarter
            k += " shl.b32 %r9,%r22,6; add.u32 %r9,%r9,%r5; and.b32 %r10,%r23,1; shl.b32 %r10,%r10,5; add.u32 %r9,%r9,%r10;\n";
            k += " cvt.u64.u32 %rd7,%r9; add.u64 %rd7,%rd6,%rd7; ld.global.u8 %r11,[%rd7];\n";      // ql
            k += " shr.u32 %r12,%r23,1; shl.b32 %r12,%r12,2; shr.u32 %r11,%r11,%r12; and.b32 %r11,%r11,15;\n";
            k += " shl.b32 %r13,%r22,5; add.u32 %r13,%r13,%r5; cvt.u64.u32 %rd8,%r13; add.u64 %rd8,%rd6,%rd8; ld.global.u8 %r14,[%rd8+128];\n";
            k += " shl.b32 %r15,%r23,1; shr.u32 %r14,%r14,%r15; and.b32 %r14,%r14,3; shl.b32 %r14,%r14,4; or.b32 %r11,%r11,%r14; sub.s32 %r11,%r11,32;\n";
            k += " shl.b32 %r16,%r22,3; shr.u32 %r17,%r5,4; add.u32 %r16,%r16,%r17; shl.b32 %r17,%r23,1; add.u32 %r16,%r16,%r17;\n";
            k += " cvt.u64.u32 %rd9,%r16; add.u64 %rd9,%rd6,%rd9; ld.global.s8 %r18,[%rd9+192];\n";
            k += " ld.global.b16 %h1,[%rd6+208]; cvt.f32.f16 %f1,%h1;\n";
            // native 6-bit: u = q + 32 per lane (element), scale d*sc per 16 elements
            k += " add.s32 %r41,%r11,32; shfl.sync.down.b32 %r42,%r41,16,31,0xffffffff;\n";                // u, u of element +16
            k += " shr.u32 %r43,%r41,4; shr.u32 %r44,%r42,4; shl.b32 %r44,%r44,2; or.b32 %r45,%r43,%r44;\n"; // top bits of both
            k += " shfl.sync.down.b32 %r46,%r45,4,31,0xffffffff; shl.b32 %r46,%r46,4; or.b32 %r47,%r45,%r46;\n";
            k += " cvt.rn.f32.s32 %f20,%r18; mul.f32 %f20,%f20,%f1; shfl.sync.down.b32 %f21,%f20,16,31,0xffffffff;\n";
            k += " shr.u32 %r48,%r7,1; mul.wide.u32 %rd20,%r48,48; add.u64 %rd20,%rd3,%rd20; and.b32 %r49,%r7,1;\n";   // unit base, odd block
            k += " setp.lt.u32 %p5,%r5,16; @!%p5 bra Q6S;\n";
            k += " and.b32 %r50,%r41,15; and.b32 %r51,%r42,15; shl.b32 %r51,%r51,4; or.b32 %r50,%r50,%r51;\n";
            k += " shl.b32 %r52,%r49,4; add.u32 %r52,%r52,%r5; cvt.u64.u32 %rd21,%r52; add.u64 %rd21,%rd20,%rd21; st.global.u8 [%rd21],%r50;\n";
            k += " and.b32 %r53,%r5,4; setp.ne.u32 %p6,%r53,0; @%p6 bra Q6S;\n";
            k += " shl.b32 %r52,%r49,3; shr.u32 %r54,%r5,3; shl.b32 %r54,%r54,2; add.u32 %r52,%r52,%r54; and.b32 %r54,%r5,3; add.u32 %r52,%r52,%r54;\n";
            k += " cvt.u64.u32 %rd21,%r52; add.u64 %rd21,%rd20,%rd21; st.global.u8 [%rd21+32],%r47;\n";
            k += "Q6S:\n @!%p2 bra DONE; cvt.rn.f16.f32 %h3,%f20; cvt.rn.f16.f32 %h4,%f21; mul.wide.u32 %rd22,%r7,4; add.u64 %rd22,%rd2,%rd22; st.global.v2.b16 [%rd22],{%h3,%h4}; bra DONE;\n";
        } else if (mode == 4) {
            k += " shr.u32 %r20,%r6,3; and.b32 %r21,%r6,7; mul.wide.u32 %rd6,%r20,176; add.u64 %rd6,%rd1,%rd6;\n";
            k += " shr.u32 %r9,%r21,1; shl.b32 %r9,%r9,5; add.u32 %r9,%r9,%r5; cvt.u64.u32 %rd7,%r9; add.u64 %rd7,%rd6,%rd7; ld.global.u8 %r10,[%rd7+48];\n";
            k += " and.b32 %r11,%r21,1; shl.b32 %r11,%r11,2; shr.u32 %r10,%r10,%r11; and.b32 %r10,%r10,15;\n";
            k += " add.u64 %rd8,%rd6,%rd30; ld.global.u8 %r12,[%rd8+16]; shr.u32 %r12,%r12,%r21; and.b32 %r12,%r12,1; shl.b32 %r12,%r12,4; add.u32 %r10,%r10,%r12;\n";
            kscale("%rd6");
            k += " ld.global.b16 %h1,[%rd6]; cvt.f32.f16 %f1,%h1; ld.global.b16 %h2,[%rd6+2]; cvt.f32.f16 %f2,%h2;\n";
            k += " cvt.rn.f32.u32 %f3,%r24; mul.f32 %f3,%f3,%f1; cvt.rn.f32.u32 %f4,%r25; mul.f32 %f4,%f4,%f2;\n";
            k += " cvt.rn.f32.u32 %f5,%r10; mul.f32 %f10,%f3,%f5; sub.f32 %f10,%f10,%f4;\n";
        } else if (mode == 9 || mode == 10) {   // Q5_0: d*(q-16), Q5_1: d*q + m; 5th bit from qh
            const int sz = mode == 9 ? 22 : 24, qh = mode == 9 ? 2 : 4, qs = qh + 4;
            L(" mul.wide.u32 %%rd6,%%r6,%d; add.u64 %%rd6,%%rd1,%%rd6;", sz);
            L(" and.b32 %%r9,%%r5,15; cvt.u64.u32 %%rd7,%%r9; add.u64 %%rd7,%%rd6,%%rd7; ld.global.u8 %%r10,[%%rd7+%d];", qs);
            k += " shr.u32 %r11,%r5,4; shl.b32 %r11,%r11,2; shr.u32 %r10,%r10,%r11; and.b32 %r10,%r10,15;\n";
            L(" shr.u32 %%r12,%%r5,3; cvt.u64.u32 %%rd8,%%r12; add.u64 %%rd8,%%rd6,%%rd8; ld.global.u8 %%r13,[%%rd8+%d];", qh);
            k += " and.b32 %r14,%r5,7; shr.u32 %r13,%r13,%r14; and.b32 %r13,%r13,1; shl.b32 %r13,%r13,4; or.b32 %r10,%r10,%r13;\n";
            k += " ld.global.b16 %h1,[%rd6]; cvt.f32.f16 %f1,%h1;\n";
            if (mode == 9) k += " sub.s32 %r10,%r10,16; cvt.rn.f32.s32 %f10,%r10; mul.f32 %f10,%f10,%f1;\n";
            else k += " ld.global.b16 %h2,[%rd6+2]; cvt.f32.f16 %f2,%h2; cvt.rn.f32.s32 %f10,%r10; fma.rn.f32 %f10,%f10,%f1,%f2;\n";
        } else if (mode == 5 || mode == 6) {
            k += " shl.b32 %r9,%r6,5; add.u32 %r9,%r9,%r5; mul.wide.u32 %rd6,%r9,2; add.u64 %rd6,%rd1,%rd6;\n";
            if (mode == 5) k += " ld.global.b16 %h1,[%rd6]; cvt.f32.f16 %f10,%h1;\n";
            else k += " ld.global.u16 %r10,[%rd6]; shl.b32 %r10,%r10,16; mov.b32 %f10,%r10;\n";
        } else {
            k += " shl.b32 %r9,%r6,5; add.u32 %r9,%r9,%r5; mul.wide.u32 %rd6,%r9,4; add.u64 %rd6,%rd1,%rd6; ld.global.f32 %f10,[%rd6];\n";
        }
        // symmetric int8 per block of 32
        k += " abs.f32 %f11,%f10;\n";
        for (int o = 16; o >= 1; o /= 2) L(" shfl.sync.bfly.b32 %%f12,%%f11,%d,31,0xffffffff; max.f32 %%f11,%%f11,%%f12;", o);
        k += " mul.f32 %f13,%f11,0f3C010204; setp.gt.f32 %p4,%f11,0f00000000; div.rn.f32 %f14,0f42FE0000,%f11; selp.f32 %f14,%f14,0f00000000,%p4;\n";
        k += " mul.f32 %f15,%f10,%f14; cvt.rni.s32.f32 %r40,%f15;\n";
        k += " mul.wide.u32 %rd15,%r7,32; add.u64 %rd15,%rd3,%rd15; add.u64 %rd15,%rd15,%rd30; st.global.s8 [%rd15],%r40;\n";
        k += " cvt.rn.f16.f32 %h3,%f13; @%p2 st.global.b16 [%rd5],%h3;\n";
    }
    k += "DONE:\n ret;\n}\n";
    return k;
}

// Expert matmul (decode): grid = (ceil(R/8), slots), 256 threads, one warp per output row.
// Row r of slot s reads expert ids[s]: weight block index = (ids[s]*R + r)*nb + b; input row = s*xstep.
static std::string gen_kernel_ex(const char* name, int mode) {
    const bool qk = mode == 4, q4 = mode == 1 || mode == 2 || qk, qm = mode == 2 || qk, q6 = mode == 3, pair = mode == 2 || q6;
    std::string k; char b[320];
    auto L = [&](const char* fmt, auto... a) { snprintf(b, sizeof b, fmt, a...); k += b; k += "\n"; };
    L(".visible .entry %s(.param .u64 pS, .param .u64 pQ, .param .u64 pXQ, .param .u64 pXD, .param .u64 pXS, .param .u64 pY,"
      " .param .u32 pC, .param .u32 pR, .param .u64 pE, .param .u32 pXST)", name);
    k += "{\n .reg .pred %p<4>; .reg .b32 %r<40>; .reg .b32 %w<8>; .reg .b32 %x<8>; .reg .f32 %f<24>; .reg .b64 %rd<24>; .reg .b16 %hs<2>; .reg .b32 %qh<2>;\n";
    k += " ld.param.u64 %rd1,[pS]; ld.param.u64 %rd2,[pQ]; ld.param.u64 %rd3,[pXQ]; ld.param.u64 %rd4,[pXD]; ld.param.u64 %rd5,[pXS]; ld.param.u64 %rd6,[pY];\n";
    k += " ld.param.u32 %r1,[pC]; ld.param.u32 %r2,[pR]; ld.param.u64 %rd15,[pE]; ld.param.u32 %r3,[pXST];\n";
    k += " mov.u32 %r4,%tid.x; shr.u32 %r5,%r4,5; and.b32 %r6,%r4,31;\n";
    k += " mov.u32 %r7,%ctaid.x; shl.b32 %r7,%r7,3; add.u32 %r7,%r7,%r5;\n";
    k += " setp.ge.u32 %p1,%r7,%r2; @%p1 bra DONE;\n";
    k += " mov.u32 %r8,%ctaid.y; mul.wide.u32 %rd16,%r8,4; add.u64 %rd16,%rd15,%rd16; ld.global.u32 %r20,[%rd16];\n";   // slot, expert
    k += " shr.u32 %r9,%r1,5; mad.lo.u32 %r21,%r20,%r2,%r7; mul.lo.u32 %r10,%r21,%r9;\n";                                // nb, weight block base
    k += " mul.lo.u32 %r22,%r8,%r3; mul.lo.u32 %r24,%r22,%r9;\n";                                                         // input block base
    k += " mov.f32 %f20,0f00000000; mov.u32 %r11,%r6;\n";
    k += "LOOP:\n setp.ge.u32 %p2,%r11,%r9; @%p2 bra END;\n";
    k += " add.u32 %r12,%r10,%r11;\n";
    if (qk) k += qk_load("rd1", "r12", "", "f1", "f9", "hs0", "hs1", "r33", "r34", "r35", "rd17", "rd18", "f21");
    else if (pair) k += " mul.wide.u32 %rd7,%r12,4; add.u64 %rd7,%rd1,%rd7; ld.global.nc.v2.b16 {%hs0,%hs1},[%rd7]; cvt.f32.f16 %f1,%hs0; cvt.f32.f16 %f9,%hs1;\n";
    else k += " mul.wide.u32 %rd7,%r12,2; add.u64 %rd7,%rd1,%rd7; ld.global.nc.b16 %hs0,[%rd7]; cvt.f32.f16 %f1,%hs0;\n";
    if (q6) k += q6_load("rd2", "r12", "", "w", 0, "qh", 0, "r30", "rd17", "rd18") + q6_unpack("w", 0, "qh", 0, "r31", "r32");
    else if (q4) k += " mul.wide.u32 %rd8,%r12,16; add.u64 %rd8,%rd2,%rd8; ld.global.nc.v4.u32 {%w0,%w1,%w2,%w3},[%rd8];\n";
    else k += " mul.wide.u32 %rd8,%r12,32; add.u64 %rd8,%rd2,%rd8; ld.global.nc.v4.u32 {%w0,%w1,%w2,%w3},[%rd8]; ld.global.nc.v4.u32 {%w4,%w5,%w6,%w7},[%rd8+16];\n";
    if (q4) for (int i = 0; i < 4; i++) L(" shr.u32 %%w%d,%%w%d,4; and.b32 %%w%d,%%w%d,0x0F0F0F0F; and.b32 %%w%d,%%w%d,0x0F0F0F0F;", 4 + i, i, 4 + i, 4 + i, i, i);
    k += " add.u32 %r13,%r24,%r11;\n";
    k += " mul.wide.u32 %rd9,%r13,32; add.u64 %rd9,%rd3,%rd9; ld.global.v4.u32 {%x0,%x1,%x2,%x3},[%rd9]; ld.global.v4.u32 {%x4,%x5,%x6,%x7},[%rd9+16];\n";
    k += " mul.wide.u32 %rd10,%r13,4; add.u64 %rd11,%rd4,%rd10; ld.global.f32 %f2,[%rd11]; add.u64 %rd12,%rd5,%rd10; ld.global.s32 %r14,[%rd12];\n";
    if (q6) {
        k += " mov.u32 %r15,0; mov.u32 %r17,0;\n";
        for (int i = 0; i < 8; i++) L(" dp4a.s32.s32 %%r%d,%%w%d,%%x%d,%%r%d;", i < 4 ? 15 : 17, i, i, i < 4 ? 15 : 17);
        k += " cvt.rn.f32.s32 %f3,%r15; cvt.rn.f32.s32 %f4,%r17; mul.f32 %f3,%f3,%f1; fma.rn.f32 %f3,%f4,%f9,%f3; fma.rn.f32 %f20,%f3,%f2,%f20;\n";
    } else {
    k += " mov.u32 %r15,0;\n";
    for (int i = 0; i < 8; i++) L(" dp4a.%s.s32 %%r15,%%w%d,%%x%d,%%r15;", q4 ? "u32" : "s32", i, i);
    if (qm) k += " cvt.rn.f32.s32 %f3,%r15; mul.f32 %f3,%f3,%f1; cvt.rn.f32.s32 %f10,%r14; mul.f32 %f10,%f10,%f9; sub.f32 %f3,%f3,%f10; fma.rn.f32 %f20,%f3,%f2,%f20;\n";
    else {
        if (q4) k += " mad.lo.s32 %r15,%r14,-8,%r15;\n";
        k += " cvt.rn.f32.s32 %f3,%r15; mul.f32 %f3,%f3,%f2; fma.rn.f32 %f20,%f3,%f1,%f20;\n";
    }
    }
    k += " add.u32 %r11,%r11,32; bra LOOP;\nEND:\n";
    for (int o = 16; o >= 1; o /= 2) L(" shfl.sync.bfly.b32 %%f8,%%f20,%d,31,0xffffffff; add.f32 %%f20,%%f20,%%f8;", o);
    k += " setp.ne.u32 %p3,%r6,0; @%p3 bra DONE;\n";
    k += " mad.lo.u32 %r16,%r8,%r2,%r7; mul.wide.u32 %rd13,%r16,4; add.u64 %rd13,%rd6,%rd13; st.global.f32 [%rd13],%f20;\n";
    k += "DONE:\n ret;\n}\n";
    return k;
}

// Router: one thread. softmax over E logits, pick top K, write ids + weights*scale (renormalized over the K if norm).
static const char* kTopkPTX =
    ".visible .entry k_topk(.param .u64 pL, .param .u32 pE, .param .u32 pK, .param .u32 pNorm, .param .f32 pScale, .param .u64 pI, .param .u64 pW)\n{\n"
    " .reg .pred %p<8>; .reg .b32 %r<24>; .reg .f32 %f<16>; .reg .b64 %rd<16>;\n"
    " mov.u32 %r1,%tid.x; setp.ne.u32 %p1,%r1,0; @%p1 bra DONE;\n"
    " ld.param.u64 %rd1,[pL]; ld.param.u32 %r2,[pE]; ld.param.u32 %r3,[pK]; ld.param.u32 %r4,[pNorm]; ld.param.f32 %f1,[pScale];\n"
    " ld.param.u64 %rd2,[pI]; ld.param.u64 %rd3,[pW];\n"
    " mov.u32 %r20,%ctaid.x; mul.lo.u32 %r21,%r20,%r2; mul.wide.u32 %rd10,%r21,4; add.u64 %rd1,%rd1,%rd10;\n"   // token = CTA
    " mul.lo.u32 %r21,%r20,%r3; mul.wide.u32 %rd10,%r21,4; add.u64 %rd2,%rd2,%rd10; add.u64 %rd3,%rd3,%rd10;\n"
    // max and sum of exp
    " mov.f32 %f2,0fF149F2CA; mov.u32 %r5,0;\n"
    "M1:\n setp.ge.u32 %p2,%r5,%r2; @%p2 bra M1E; mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f3,[%rd5]; max.f32 %f2,%f2,%f3;\n"
    " add.u32 %r5,%r5,1; bra M1;\nM1E:\n"
    " mov.f32 %f4,0f00000000; mov.u32 %r5,0;\n"
    "M2:\n setp.ge.u32 %p2,%r5,%r2; @%p2 bra M2E; mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f3,[%rd5];\n"
    " sub.f32 %f3,%f3,%f2; mul.f32 %f3,%f3,0f3FB8AA3B; ex2.approx.f32 %f3,%f3; add.f32 %f4,%f4,%f3; add.u32 %r5,%r5,1; bra M2;\nM2E:\n"
    // K passes of argmax over unused experts
    " mov.f32 %f5,0f00000000; mov.u32 %r7,0;\n"
    "K1:\n setp.ge.u32 %p3,%r7,%r3; @%p3 bra K1E;\n"
    " mov.f32 %f6,0fF149F2CA; mov.u32 %r8,0; mov.u32 %r5,0;\n"
    "K2:\n setp.ge.u32 %p2,%r5,%r2; @%p2 bra K2E;\n"
    " mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f3,[%rd5]; setp.gt.f32 %p5,%f3,%f6; @%p5 mov.f32 %f6,%f3; @%p5 mov.u32 %r8,%r5;\n"
    "K2N:\n add.u32 %r5,%r5,1; bra K2;\nK2E:\n"
    " mul.wide.u32 %rd6,%r8,4; add.u64 %rd6,%rd1,%rd6; mov.f32 %f11,0fF149F2CA; st.global.f32 [%rd6],%f11;"   // taken: the logits are scratch
    " sub.f32 %f7,%f6,%f2; mul.f32 %f7,%f7,0f3FB8AA3B; ex2.approx.f32 %f7,%f7; add.f32 %f5,%f5,%f7;\n"
    " mul.wide.u32 %rd7,%r7,4; add.u64 %rd8,%rd2,%rd7; st.global.u32 [%rd8],%r8; add.u64 %rd9,%rd3,%rd7; st.global.f32 [%rd9],%f7;\n"
    " add.u32 %r7,%r7,1; bra K1;\nK1E:\n"
    " setp.ne.u32 %p6,%r4,0; selp.f32 %f8,%f5,%f4,%p6; div.rn.f32 %f9,%f1,%f8; mov.u32 %r7,0;\n"
    "K3:\n setp.ge.u32 %p3,%r7,%r3; @%p3 bra DONE; mul.wide.u32 %rd7,%r7,4; add.u64 %rd9,%rd3,%rd7; ld.global.f32 %f10,[%rd9]; mul.f32 %f10,%f10,%f9; st.global.f32 [%rd9],%f10;\n"
    " add.u32 %r7,%r7,1; bra K3;\n"
    "DONE:\n ret;\n}\n"
    // Counting sort of N (token, expert) pairs (token-major ids I / weights W, K per token) by expert, one CTA of 1024:
    // Off[E+1] row ranges per expert, SI = token of each sorted row, SW its weight. E <= 256.
    ".visible .entry k_moe_sort(.param .u64 pI, .param .u64 pW, .param .u32 pN, .param .u32 pE, .param .u32 pK, .param .u64 pOff, .param .u64 pSI, .param .u64 pSW, .param .u64 pInv)\n{\n"
    " .reg .pred %p<4>; .reg .b32 %r<24>; .reg .f32 %f<4>; .reg .b64 %rd<16>; .shared .align 4 .b32 cnt[256]; .shared .align 4 .b32 cur[256];\n"
    " ld.param.u64 %rd1,[pI]; ld.param.u64 %rd2,[pW]; ld.param.u32 %r1,[pN]; ld.param.u32 %r2,[pE]; ld.param.u32 %r3,[pK];\n"
    " ld.param.u64 %rd3,[pOff]; ld.param.u64 %rd4,[pSI]; ld.param.u64 %rd5,[pSW]; mov.u32 %r4,%tid.x; mov.u64 %rd6,cnt; mov.u64 %rd7,cur;\n"
    " mov.u32 %r5,%r4;\nZ:\n setp.ge.u32 %p1,%r5,%r2; @%p1 bra ZE; mul.wide.u32 %rd8,%r5,4; add.u64 %rd8,%rd6,%rd8; st.shared.u32 [%rd8],0; add.u32 %r5,%r5,1024; bra Z;\nZE:\n bar.sync 0;\n"
    " mov.u32 %r5,%r4;\nC:\n setp.ge.u32 %p1,%r5,%r1; @%p1 bra CE; mul.wide.u32 %rd8,%r5,4; add.u64 %rd8,%rd1,%rd8; ld.global.u32 %r6,[%rd8];\n"
    " mul.wide.u32 %rd9,%r6,4; add.u64 %rd9,%rd6,%rd9; atom.shared.add.u32 %r7,[%rd9],1; add.u32 %r5,%r5,1024; bra C;\nCE:\n bar.sync 0;\n"
    " setp.ne.u32 %p2,%r4,0; @%p2 bra PE; mov.u32 %r8,0; mov.u32 %r5,0;\n"
    "P:\n setp.ge.u32 %p1,%r5,%r2; @%p1 bra PD; mul.wide.u32 %rd8,%r5,4; add.u64 %rd9,%rd6,%rd8; ld.shared.u32 %r9,[%rd9]; add.u64 %rd10,%rd7,%rd8; st.shared.u32 [%rd10],%r8;\n"
    " add.u64 %rd11,%rd3,%rd8; st.global.u32 [%rd11],%r8; add.u32 %r8,%r8,%r9; add.u32 %r5,%r5,1; bra P;\n"
    "PD:\n mul.wide.u32 %rd8,%r2,4; add.u64 %rd11,%rd3,%rd8; st.global.u32 [%rd11],%r8;\nPE:\n bar.sync 0;\n"
    " mov.u32 %r5,%r4;\nS:\n setp.ge.u32 %p1,%r5,%r1; @%p1 bra DONE; mul.wide.u32 %rd8,%r5,4; add.u64 %rd9,%rd1,%rd8; ld.global.u32 %r6,[%rd9]; add.u64 %rd9,%rd2,%rd8; ld.global.f32 %f1,[%rd9];\n"
    " mul.wide.u32 %rd9,%r6,4; add.u64 %rd9,%rd7,%rd9; atom.shared.add.u32 %r10,[%rd9],1; div.u32 %r11,%r5,%r3;\n"
    " mul.wide.u32 %rd12,%r10,4; add.u64 %rd13,%rd4,%rd12; st.global.u32 [%rd13],%r11; add.u64 %rd13,%rd5,%rd12; st.global.f32 [%rd13],%f1;\n"
    " ld.param.u64 %rd14,[pInv]; setp.ne.u64 %p3,%rd14,0; add.u64 %rd15,%rd14,%rd8; @%p3 st.global.u32 [%rd15],%r10; add.u32 %r5,%r5,1024; bra S;\n"   // pair -> its row
    "DONE:\n ret;\n}\n"
    // X[j] += sum_s w[s]*T[s*D+j]
    ".visible .entry k_wsum(.param .u64 pX, .param .u64 pT, .param .u64 pW, .param .u32 pK, .param .u32 pD)\n{\n"
    " .reg .pred %p<4>; .reg .b32 %r<16>; .reg .f32 %f<8>; .reg .b64 %rd<12>;\n"
    " ld.param.u64 %rd1,[pX]; ld.param.u64 %rd2,[pT]; ld.param.u64 %rd3,[pW]; ld.param.u32 %r1,[pK]; ld.param.u32 %r2,[pD];\n"
    " mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r6,%r3,%r4,%r5; setp.ge.u32 %p1,%r6,%r2; @%p1 bra DONE;\n"
    " mul.wide.u32 %rd4,%r6,4; add.u64 %rd4,%rd1,%rd4; ld.global.f32 %f1,[%rd4]; mov.u32 %r7,0;\n"
    "L:\n setp.ge.u32 %p2,%r7,%r1; @%p2 bra E; mul.wide.u32 %rd5,%r7,4; add.u64 %rd5,%rd3,%rd5; ld.global.f32 %f2,[%rd5];\n"
    " mad.lo.u32 %r8,%r7,%r2,%r6; mul.wide.u32 %rd6,%r8,4; add.u64 %rd6,%rd2,%rd6; ld.global.f32 %f3,[%rd6]; fma.rn.f32 %f1,%f2,%f3,%f1;\n"
    " add.u32 %r7,%r7,1; bra L;\nE:\n st.global.f32 [%rd4],%f1;\n"
    "DONE:\n ret;\n}\n";

// x (f32) -> int8 blocks of 32 with f32 scale and int32 sum. grid = (nb, n_tok), 32 threads.
static const char* kQuantPTX =
    ".visible .entry k_quant(.param .u64 pX, .param .u64 pXQ, .param .u64 pXD, .param .u64 pXS, .param .u32 pC)\n{\n"
    " .reg .pred %p<4>; .reg .b32 %r<20>; .reg .f32 %f<12>; .reg .b64 %rd<12>;\n"
    " ld.param.u64 %rd1,[pX]; ld.param.u64 %rd2,[pXQ]; ld.param.u64 %rd3,[pXD]; ld.param.u64 %rd4,[pXS]; ld.param.u32 %r1,[pC];\n"
    " mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ctaid.y; mov.u32 %r4,%tid.x; shr.u32 %r5,%r1,5;\n"
    " mul.lo.u32 %r6,%r3,%r1; shl.b32 %r7,%r2,5; add.u32 %r6,%r6,%r7; add.u32 %r6,%r6,%r4;\n"   // element index
    " mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f1,[%rd5];\n"
    " abs.f32 %f2,%f1;\n"
    " shfl.sync.bfly.b32 %f3,%f2,16,31,0xffffffff; max.f32 %f2,%f2,%f3;\n"
    " shfl.sync.bfly.b32 %f3,%f2,8,31,0xffffffff; max.f32 %f2,%f2,%f3;\n"
    " shfl.sync.bfly.b32 %f3,%f2,4,31,0xffffffff; max.f32 %f2,%f2,%f3;\n"
    " shfl.sync.bfly.b32 %f3,%f2,2,31,0xffffffff; max.f32 %f2,%f2,%f3;\n"
    " shfl.sync.bfly.b32 %f3,%f2,1,31,0xffffffff; max.f32 %f2,%f2,%f3;\n"
    " mul.f32 %f4,%f2,0f3C010204;\n"                                   // d = amax/127
    " setp.gt.f32 %p1,%f2,0f00000000; div.rn.f32 %f5,0f42FE0000,%f2; selp.f32 %f5,%f5,0f00000000,%p1;\n"
    " mul.f32 %f6,%f1,%f5; cvt.rni.s32.f32 %r8,%f6;\n"
    " mov.u32 %r9,%r8;\n"
    " shfl.sync.bfly.b32 %r10,%r9,16,31,0xffffffff; add.s32 %r9,%r9,%r10;\n"
    " shfl.sync.bfly.b32 %r10,%r9,8,31,0xffffffff; add.s32 %r9,%r9,%r10;\n"
    " shfl.sync.bfly.b32 %r10,%r9,4,31,0xffffffff; add.s32 %r9,%r9,%r10;\n"
    " shfl.sync.bfly.b32 %r10,%r9,2,31,0xffffffff; add.s32 %r9,%r9,%r10;\n"
    " shfl.sync.bfly.b32 %r10,%r9,1,31,0xffffffff; add.s32 %r9,%r9,%r10;\n"
    " cvt.u64.u32 %rd6,%r6; add.u64 %rd6,%rd2,%rd6; st.global.s8 [%rd6],%r8;\n"
    " setp.ne.u32 %p2,%r4,0; @%p2 bra DONE;\n"
    " mad.lo.u32 %r11,%r3,%r5,%r2; mul.wide.u32 %rd7,%r11,4;\n"
    " add.u64 %rd8,%rd3,%rd7; st.global.f32 [%rd8],%f4; add.u64 %rd9,%rd4,%rd7; st.global.s32 [%rd9],%r9;\n"
    "DONE:\n ret;\n}\n";

template <class T> static bool load_sym(HMODULE h, T& fp, const char* n) {
    fp = (T)(void*)GetProcAddress(h, n);
    return fp != nullptr;
}


// Set ITHACA_PROF=1 to time every kernel (synchronizes after each launch, slows things down).
static bool g_prof = getenv("ITHACA_PROF") != nullptr;
static double g_pt[32]; static long g_pc[32]; static long g_ptot;
static void prof_end(int slot, double t0) {
    cuStreamSynchronize(nullptr); cuCtxSynchronize();
    g_pt[slot] += now_sec() - t0; g_pc[slot]++;
    if (++g_ptot % 4000 == 0) {
        static const char* nm[32] = {"add", "bias", "silu", "silu_split", "f16", "copy2d", "rmsnorm", "rope", "attn", "kvstore", "attn_comb", "gelu", "gather", "scatter", "attn_gqa",
                                     "", "", "", "", "", "mm_q4", "mm_q8", "mm_q4m"};
        fprintf(stderr, "[prof]");
        for (int i = 0; i < 32; i++) if (g_pc[i]) fprintf(stderr, " %s %.1fus x%ld |", nm[i], g_pt[i] / g_pc[i] * 1e6, g_pc[i]);
        fprintf(stderr, "\n");
    }
}

// Set ITHACA_KPROF=1 for GPU-side kernel times (events around each launch, no graphs; per token averages).
static CUresult(CUAPI* cuEventElapsedTime)(float*, void*, void*);
static bool g_kprof = getenv("ITHACA_KPROF") != nullptr;
struct KEv { void* a; void* b; int tag; int shape; };
struct KShape { int kind, rows, cols; double t; long c; };
static KShape g_ksh[48]; static int g_nsh = 0, g_cur_shape = -1;
static void kprof_shape(int kind, int rows, int cols) {
    if (!g_kprof) return;
    for (int i = 0; i < g_nsh; i++) if (g_ksh[i].kind == kind && g_ksh[i].rows == rows && g_ksh[i].cols == cols) { g_cur_shape = i; return; }
    if (g_nsh < 48) { g_ksh[g_nsh] = {kind, rows, cols, 0, 0}; g_cur_shape = g_nsh++; } else g_cur_shape = -1;
}
static std::vector<KEv> g_kev; static size_t g_kevn = 0;
static double g_kt[64]; static long g_kc[64]; static long g_kflush = 0; static double g_kwall = 0, g_kw0 = 0;
static CUresult klaunch(int tag, void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned sh, void* st, void** a) {
    if (!g_kprof || !cuEventElapsedTime) return cuLaunchKernel(f, gx, gy, gz, bx, 1, 1, sh, st, a, nullptr);
    if (g_kevn == g_kev.size()) { KEv e{}; cuEventCreate(&e.a, 0); cuEventCreate(&e.b, 0); g_kev.push_back(e); }
    KEv& e = g_kev[g_kevn++]; e.tag = tag; e.shape = tag >= 31 && tag <= 37 ? g_cur_shape : -1; if (e.shape >= 0) g_cur_shape = -1;
    cuEventRecord(e.a, st);
    CUresult r = cuLaunchKernel(f, gx, gy, gz, bx, 1, 1, sh, st, a, nullptr);
    cuEventRecord(e.b, st);
    return r;
}
static void kprof_flush() {   // after a stream sync
    if (!g_kprof || !g_kevn) return;
    const double t = now_sec();
    if (g_kw0 > 0) g_kwall += t - g_kw0;
    g_kw0 = t;
    for (size_t i = 0; i < g_kevn; i++) { float ms = 0; cuEventElapsedTime(&ms, g_kev[i].a, g_kev[i].b); g_kt[g_kev[i].tag] += ms * 1e-3; g_kc[g_kev[i].tag]++; if (g_kev[i].shape >= 0) { g_ksh[g_kev[i].shape].t += ms * 1e-3; g_ksh[g_kev[i].shape].c++; } }
    g_kevn = 0;
    if (++g_kflush % 64) return;
    static const char* nm[64] = {"add", "bias", "silu", "silu_split", "f16", "copy2d", "rmsnorm", "rope", "attn", "kvstore", "attn_comb", "gelu", "gather", "scatter", "kvstore_q8",
        "oai", "xbias", "rowexp", "ssm_conv", "ssm_scan", "ssm_gnorm", "sconv", "dnet", "sigmul", "ssm_scan1", "mla", "gadd", "ssm_scan_r2", "ssm_scan_r4", "ssm_scan_r8",
        "quant", "mv_q4", "mv_q8", "mv_q4m", "mv_q6", "mv_q4k", "mv_tile", "mv_iq", "raw", "x_quant", "mv_experts", "topk", "wsum", "normq", "qkpost", "combq"};
    double tot = 0; long cnt = 0;
    for (int i = 0; i < 64; i++) { tot += g_kt[i]; cnt += g_kc[i]; }
    fprintf(stderr, "[kprof] per token: kernels %.0f us (%.1f launches), wall %.0f us\n", tot / 64 * 1e6, cnt / 64.0, g_kwall / 63 * 1e6);
    for (int i = 0; i < 64; i++) if (g_kc[i]) fprintf(stderr, "[kprof]   %-11s %7.1f us  x%5.1f  (%.2f us each)\n", nm[i], g_kt[i] / 64 * 1e6, g_kc[i] / 64.0, g_kt[i] / g_kc[i] * 1e6);
    for (int i = 0; i < g_nsh; i++) if (g_ksh[i].c) { const double bpw = g_ksh[i].kind == 0 ? 0.5625 : g_ksh[i].kind == 1 ? 1.0625 : g_ksh[i].kind == 2 ? 0.625 : g_ksh[i].kind == 3 ? 0.75 : g_ksh[i].kind == 4 ? 0.5625 : 0.4;
        fprintf(stderr, "[kprof]     kind %2d %6d x %6d  %7.1f us x%5.1f  (%.1f us each, %.0f GB/s)\n", g_ksh[i].kind, g_ksh[i].rows, g_ksh[i].cols, g_ksh[i].t / 64 * 1e6, g_ksh[i].c / 64.0, g_ksh[i].t / g_ksh[i].c * 1e6, (double)g_ksh[i].rows * g_ksh[i].cols * bpw / (g_ksh[i].t / g_ksh[i].c) / 1e9); g_ksh[i].t = 0; g_ksh[i].c = 0; }
    for (int i = 0; i < 64; i++) { g_kt[i] = 0; g_kc[i] = 0; }
    g_kwall = 0;
}

// ITHACA_NO_FUSE=1 turns every fused decode kernel off; a list (normq,qkpost,comb,multi,glu) only those.
static bool no_fuse(const char* what) {
    static const char* e = getenv("ITHACA_NO_FUSE");
    return e && (!strcmp(e, "1") || strstr(e, what));
}

bool CudaTier::init(std::string& info) {
    HMODULE h = LoadLibraryA("nvcuda.dll");
    if (!h) { info = "no NVIDIA driver (nvcuda.dll) - CPU only"; return false; }
    bool g = load_sym(h, cuInit, "cuInit") && load_sym(h, cuDeviceGet, "cuDeviceGet") &&
             load_sym(h, cuDeviceGetCount, "cuDeviceGetCount") && load_sym(h, cuDeviceGetName, "cuDeviceGetName") &&
             load_sym(h, cuCtxCreate, "cuCtxCreate_v2") && load_sym(h, cuCtxSetCurrent, "cuCtxSetCurrent") &&
             load_sym(h, cuModuleLoadDataEx, "cuModuleLoadDataEx") && load_sym(h, cuModuleGetFunction, "cuModuleGetFunction") &&
             load_sym(h, cuMemAlloc, "cuMemAlloc_v2") && load_sym(h, cuMemFree, "cuMemFree_v2") &&
             load_sym(h, cuMemcpyHtoD, "cuMemcpyHtoD_v2") && load_sym(h, cuMemcpyDtoH, "cuMemcpyDtoH_v2") &&
             load_sym(h, cuMemGetInfo, "cuMemGetInfo_v2") && load_sym(h, cuLaunchKernel, "cuLaunchKernel") && load_sym(h, cuCtxSynchronize, "cuCtxSynchronize") && load_sym(h, cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") &&
             load_sym(h, cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") && load_sym(h, cuStreamCreate, "cuStreamCreate") && load_sym(h, cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2") && load_sym(h, cuMemsetD8Async, "cuMemsetD8Async") &&
             load_sym(h, cuStreamSynchronize, "cuStreamSynchronize") && load_sym(h, cuMemHostAlloc, "cuMemHostAlloc") &&
             load_sym(h, cuEventCreate, "cuEventCreate") && load_sym(h, cuEventRecord, "cuEventRecord") && load_sym(h, cuEventSynchronize, "cuEventSynchronize");
    load_sym(h, cuMemFreeHost, "cuMemFreeHost"); load_sym(h, cuEventElapsedTime, "cuEventElapsedTime"); load_sym(h, cuStreamWaitEvent, "cuStreamWaitEvent"); load_sym(h, cuMemHostRegister, "cuMemHostRegister_v2"); load_sym(h, cuMemHostUnregister, "cuMemHostUnregister"); load_sym(h, cuMemGetAddressRange, "cuMemGetAddressRange_v2");   // parking only
    has_graphs_ = load_sym(h, cuStreamBeginCapture, "cuStreamBeginCapture_v2") && load_sym(h, cuStreamEndCapture, "cuStreamEndCapture") &&
                  load_sym(h, cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags") && load_sym(h, cuGraphLaunch, "cuGraphLaunch") &&
                  load_sym(h, cuGraphExecDestroy, "cuGraphExecDestroy") && load_sym(h, cuGraphDestroy, "cuGraphDestroy");
    if (!g) { info = "NVIDIA driver too old"; return false; }
    int cnt = 0;
    if (cuInit(0) || cuDeviceGetCount(&cnt) || cnt < 1) { info = "no CUDA device"; return false; }
    CUdevice dev; cuDeviceGet(&dev, 0);
    char nm[256] = {0}; cuDeviceGetName(nm, 255, dev); name = nm;
    if (cuCtxCreate(&ctx_, 0, dev)) { info = "cuCtxCreate failed"; return false; }
    char log[8192] = {0};
    int opts[2] = {5 /*CU_JIT_ERROR_LOG_BUFFER*/, 6 /*CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES*/};
    void* vals[2] = {log, (void*)(uintptr_t)sizeof(log)};
    void* mod = nullptr;
    std::string ptx = ".version 6.0\n.target sm_61\n.address_size 64\n" + gen_kernel("mv_q4", 1) + gen_kernel("mv_q8", 0) + gen_kernel("mv_q4m", 2) + gen_kernel("mv_q6", 3) + gen_kernel("mv_q4k", 4) +
        gen_mv1("mv1_q4", 1, 4) + gen_mv1("mv1_q8", 0, 4) + gen_mv1("mv1_q4m", 2, 4) + gen_mv1("mv1_q6", 3, 4) + gen_mv1("mv1_q4k", 4, 4) +
        gen_mv1("mvs_q4", 1, 1) + gen_mv1("mvs_q8", 0, 1) + gen_mv1("mvs_q4m", 2, 1) + gen_mv1("mvs_q6", 3, 1) + gen_mv1("mvs_q4k", 4, 1) + kQuantPTX + fuse_ops_ptx() + gpu_ops_ptx() +
                      gen_kernel_ex("mx_q4", 1) + gen_kernel_ex("mx_q8", 0) + gen_kernel_ex("mx_q4m", 2) + gen_kernel_ex("mx_q6", 3) + gen_kernel_ex("mx_q4k", 4) + kTopkPTX;
    for (int m = 0; m < 11; m++) ptx += gen_cv(m);
    {   // fused decode variants: q/k/v in one launch (1 or 4 rows per warp), gate + up + activation + quantize
        static const char* kn[N_KINDS] = {"q8", "q4", "q4m", "q6", "q4k"};   // by gen mode
        for (int m = 0; m < N_KINDS; m++) {
            ptx += gen_mv1((std::string("mvm1_") + kn[m]).c_str(), m, 1, 1);
            ptx += gen_mv1((std::string("mvm4_") + kn[m]).c_str(), m, 4, 1);
            ptx += gen_mv1((std::string("mvg_") + kn[m]).c_str(), m, 8, 2);
            for (int T : {4, 8}) {   // draft checks
                ptx += gen_mvt((std::string("mvt") + std::to_string(T) + "_" + kn[m]).c_str(), m, 4, T);
                ptx += gen_mvt((std::string("mvt") + std::to_string(T) + "s_" + kn[m]).c_str(), m, 1, T);
            }
        }
    }
    ptx += iq_ptx();
    if (getenv("ITHACA_DUMP_PTX")) { FILE* f = fopen(getenv("ITHACA_DUMP_PTX"), "wb"); if (f) { fwrite(ptx.data(), 1, ptx.size(), f); fclose(f); } }
    if (cuModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals)) { info = std::string("PTX JIT failed: ") + log; return false; }
    for (int m = 0; m < 11; m++) cuModuleGetFunction(&cv_[m], mod, kCvNames[m]);
    cuModuleGetFunction(&fe_[K_Q4_0], mod, "mx_q4"); cuModuleGetFunction(&fe_[K_Q8_0], mod, "mx_q8"); cuModuleGetFunction(&fe_[K_Q4M], mod, "mx_q4m"); cuModuleGetFunction(&fe_[K_Q6], mod, "mx_q6"); cuModuleGetFunction(&fe_[K_Q4K], mod, "mx_q4k");
    for (int i = 0; i < N_IQ; i++) {
        const char* v[3] = {"4_1", "1_1", "2_8"};
        for (int j = 0; j < 3; j++) cuModuleGetFunction(&fiq_[i][j], mod, (std::string("iqmv_") + iq_name(i) + "_" + v[j]).c_str());
        cuModuleGetFunction(&fiqq8_[i], mod, (std::string("iqq8_") + iq_name(i)).c_str());
        cuModuleGetFunction(&fiqx_[i], mod, (std::string("iqmx_") + iq_name(i)).c_str());
    }
    cuModuleGetFunction(&ftopk_, mod, "k_topk"); cuModuleGetFunction(&fwsum_, mod, "k_wsum"); cuModuleGetFunction(&fsort_, mod, "k_moe_sort");
    cuModuleGetFunction(&fn1_[K_Q4_0], mod, "mv1_q4"); cuModuleGetFunction(&fn1_[K_Q8_0], mod, "mv1_q8"); cuModuleGetFunction(&fn1_[K_Q4M], mod, "mv1_q4m"); cuModuleGetFunction(&fn1_[K_Q6], mod, "mv1_q6"); cuModuleGetFunction(&fn1_[K_Q4K], mod, "mv1_q4k");
    {   // kind -> generator mode: K_Q4_0 = q4 (mode 1), K_Q8_0 = q8 (mode 0), K_Q4M = q4m, K_Q6 = q6, K_Q4K = q4k
        static const char* kk[N_KINDS] = {"q4", "q8", "q4m", "q6", "q4k"};
        for (int i = 0; i < N_KINDS; i++) {
            cuModuleGetFunction(&fmm_[i][0], mod, (std::string("mvm1_") + kk[i]).c_str());
            cuModuleGetFunction(&fmm_[i][1], mod, (std::string("mvm4_") + kk[i]).c_str());
            cuModuleGetFunction(&fglu_[i], mod, (std::string("mvg_") + kk[i]).c_str());
            for (int t = 0; t < 2; t++) {
                const std::string T = t ? "8" : "4";
                cuModuleGetFunction(&fmt_[i][t][0], mod, ("mvt" + T + "s_" + kk[i]).c_str());
                cuModuleGetFunction(&fmt_[i][t][1], mod, ("mvt" + T + "_" + kk[i]).c_str());
            }
        }
        cuModuleGetFunction(&fnormq_[0], mod, "k_normq8"); cuModuleGetFunction(&fnormq_[1], mod, "k_normq16"); cuModuleGetFunction(&fnormq_[2], mod, "k_normq32"); cuModuleGetFunction(&fqkpost_, mod, "k_qkpost"); cuModuleGetFunction(&fcombq_, mod, "k_attn_combq"); cuModuleGetFunction(&fmcomb_, mod, "k_moe_comb");
    }
    cuModuleGetFunction(&fns_[K_Q4_0], mod, "mvs_q4"); cuModuleGetFunction(&fns_[K_Q8_0], mod, "mvs_q8"); cuModuleGetFunction(&fns_[K_Q4M], mod, "mvs_q4m"); cuModuleGetFunction(&fns_[K_Q6], mod, "mvs_q6"); cuModuleGetFunction(&fns_[K_Q4K], mod, "mvs_q4k");
    if (cuModuleGetFunction(&fn_[K_Q4_0], mod, "mv_q4") || cuModuleGetFunction(&fn_[K_Q8_0], mod, "mv_q8") || cuModuleGetFunction(&fn_[K_Q4M], mod, "mv_q4m") || cuModuleGetFunction(&fn_[K_Q6], mod, "mv_q6") || cuModuleGetFunction(&fn_[K_Q4K], mod, "mv_q4k")) {
        info = "kernel lookup failed"; return false;
    }
    static const char* opn[N_OPS] = {"k_add", "k_bias", "k_silu", "k_silu_split", "k_f16", "k_copy2d", "k_rmsnorm", "k_rope", "k_attn", "k_kvstore", "k_attn_comb", "k_gelu", "k_gather", "k_scatter", "k_kvstore_q8", "k_oai", "k_xbias", "k_rowexp", "k_ssm_conv", "k_ssm_scan", "k_ssm_gnorm", "k_sconv", "k_dnet", "k_sigmul", "k_ssm_scan1", "k_mla", "k_gadd", "k_ssm_scan_r2", "k_ssm_scan_r4", "k_ssm_scan_r8"};
    if (cuModuleGetFunction(&quant_, mod, "k_quant")) { info = "kernel lookup failed: k_quant"; return false; }
    for (int i = 0; i < N_OPS; i++)
        if (cuModuleGetFunction(&ops_[i], mod, opn[i])) { info = std::string("kernel lookup failed: ") + opn[i]; return false; }
    if (cuStreamCreate(&st_, 1 /*non-blocking*/)) { info = "stream create failed"; return false; }
    cuStreamCreate(&up_, 1);
    {
        std::vector<uint8_t> t = iq_tables_blob();
        if (!cuMemAlloc(&iqtab_, t.size()) && cuMemcpyHtoD(iqtab_, t.data(), t.size())) { cuMemFree(iqtab_); iqtab_ = 0; }
    }
    ok_ = true;
    info = "GPU: " + name;
    return true;
}

void CudaTier::bind_thread() { if (ok_) cuCtxSetCurrent(ctx_); }

bool CudaTier::mem_info(size_t& f, size_t& t) {
    if (!ok_) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuMemGetInfo(&f, &t) == 0;
}

uint64_t CudaTier::alloc(size_t bytes) {
    if (!ok_) return 0;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    CUdeviceptr p = 0;
    if (cuMemAlloc(&p, bytes ? bytes : 4)) return 0;
    return p;
}

bool CudaTier::htod(uint64_t dst, const void* src, size_t bytes) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    // From pageable memory cuMemcpyHtoD can return before its DMA lands, and the compute stream is non-blocking
    // (not ordered after the legacy stream): wait for the copy so kernels launched next see the data.
    return cuMemcpyHtoD(dst, src, bytes) == 0 && cuStreamSynchronize(nullptr) == 0;
}

bool CudaTier::dtoh(void* dst, uint64_t src, size_t bytes) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    if (cuMemcpyDtoHAsync(dst, src, bytes, st_)) return false;
    bool ok = cuStreamSynchronize(st_) == 0;
    kprof_flush();
    return ok;
}

bool CudaTier::dtoh_async(void* dst, uint64_t src, size_t bytes) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuMemcpyDtoHAsync(dst, src, bytes, st_) == 0;
}

bool CudaTier::htod_async(uint64_t dst, const void* src, size_t bytes) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuMemcpyHtoDAsync(dst, src, bytes, st_) == 0;
}

bool CudaTier::begin_capture() {
    if (!has_graphs_ || g_prof || g_kprof || getenv("ITHACA_NO_GRAPH")) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuStreamBeginCapture(st_, 2 /*relaxed*/) == 0;
}

void* CudaTier::end_capture() {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    void* g = nullptr; void* e = nullptr;
    if (cuStreamEndCapture(st_, &g) || !g) return nullptr;
    if (cuGraphInstantiateWithFlags(&e, g, 0)) e = nullptr;
    cuGraphDestroy(g);
    return e;
}

bool CudaTier::graph_launch(void* exec) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuGraphLaunch(exec, st_) == 0;
}

void CudaTier::graph_destroy(void* exec) {
    if (!exec) return;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    cuGraphExecDestroy(exec);
}

bool CudaTier::launch(Op op, unsigned gx, unsigned gy, unsigned block, std::initializer_list<void*> args) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    void* a[24]; int n = 0;
    for (void* p : args) a[n++] = p;
    double t0 = g_prof ? now_sec() : 0;
    bool ok = klaunch(op, ops_[op], gx, gy, 1, block, 0, st_, a) == 0;
    if (g_prof) prof_end(op, t0);
    return ok;
}

bool CudaTier::ew(Op op, unsigned n, std::initializer_list<void*> args) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    void* a[24]; int k = 0;
    for (void* p : args) a[k++] = p;
    a[k++] = &n;
    double t0 = g_prof ? now_sec() : 0;
    bool ok = klaunch(op, ops_[op], (n + 255) / 256, 1, 1, 256, 0, st_, a) == 0;
    if (g_prof) prof_end(op, t0);
    return ok;
}

void* CudaTier::load_module(const std::string& ptx, std::string& log) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    char buf[16384] = {0};
    int opts[2] = {5, 6};
    void* vals[2] = {buf, (void*)(uintptr_t)sizeof(buf)};
    void* mod = nullptr;
    if (cuModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals)) { log = buf; return nullptr; }
    return mod;
}

void* CudaTier::function(void* mod, const char* name) {
    void* f = nullptr;
    return cuModuleGetFunction(&f, mod, name) ? nullptr : f;
}

bool CudaTier::launch_raw(void* fn, unsigned gx, unsigned gy, unsigned gz, unsigned block, unsigned shmem, void** args) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return klaunch(38, fn, gx, gy, gz, block, shmem, st_, args) == 0;
}

bool CudaTier::dtod(uint64_t dst, uint64_t src, size_t bytes) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuMemcpyDtoDAsync(dst, src, bytes, st_) == 0;
}

bool CudaTier::zero(uint64_t dst, size_t bytes) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuMemsetD8Async(dst, 0, bytes, st_) == 0;
}

bool CudaTier::sync() {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuStreamSynchronize(st_) == 0;
}

void CudaTier::release_act() {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    cuStreamSynchronize(st_);
    if (xq_) { cuMemFree(xq_); cuMemFree(xd_); cuMemFree(xs_); }
    if (xq2_) { cuMemFree(xq2_); cuMemFree(xd2_); cuMemFree(xs2_); }
    xq_ = xd_ = xs_ = xq2_ = xd2_ = xs2_ = 0; cap_q_ = 0; qx_src_ = 0;
    if (dx_) cuMemFree(dx_);
    if (dy_) cuMemFree(dy_);
    dx_ = dy_ = 0; cap_x_ = cap_y_ = 0;
}

bool CudaTier::reserve_act(size_t elems) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    if (elems <= cap_q_) return true;
    if (xq_) { cuMemFree(xq_); cuMemFree(xd_); cuMemFree(xs_); }
    if (xq2_) { cuMemFree(xq2_); cuMemFree(xd2_); cuMemFree(xs2_); }
    xq_ = xd_ = xs_ = xq2_ = xd2_ = xs2_ = 0; cap_q_ = 0; qx_src_ = 0;
    if (cuMemAlloc(&xq_, elems) || cuMemAlloc(&xd_, elems / 32 * 4 + 4) || cuMemAlloc(&xs_, elems / 32 * 4 + 4)) return false;
    if (cuMemAlloc(&xq2_, elems) || cuMemAlloc(&xd2_, elems / 32 * 4 + 4) || cuMemAlloc(&xs2_, elems / 32 * 4 + 4)) return false;
    cap_q_ = elems;
    return true;
}

bool CudaTier::matmul_dev(uint64_t W, uint64_t qoff, int kind, uint64_t dX, int n, int cols, int rows, uint64_t dY, bool same_x) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    if ((size_t)n * cols > cap_q_ && !reserve_act((size_t)n * cols)) { qx_src_ = 0; return false; }
    double t0 = g_prof ? now_sec() : 0;
    unsigned c = (unsigned)cols, r = (unsigned)rows, un = (unsigned)n;
    void* qa[5] = {&dX, &xq_, &xd_, &xs_, &c};
    if (!(same_x && qx_src_ == dX && qx_n_ == n && qx_cols_ == cols)) {   // q/k/v and gate/up share one quantized input
        if (klaunch(30, quant_, c / 32, un, 1, 32, 0, st_, qa)) return false;
        qx_src_ = dX; qx_n_ = n; qx_cols_ = cols;
    }
    kprof_shape(kind, rows, cols);
    uint64_t Q = W + qoff;
    void* args[9] = {&W, &Q, &xq_, &xd_, &xs_, &dY, &c, &r, &un};
    // Single tokens: kernels without the token tile; 4 rows per warp, or 1 when that would leave too few CTAs.
    if (kind >= K_IQ) {   // IQ: decode inside the matmul
        const int i = kind - K_IQ;
        uint64_t T = iqtab_;
        void* ia[9] = {&W, &T, &xq_, &xd_, &xs_, &dY, &c, &r, &un};
        const int v = n > 1 ? 2 : r / (8 * 4) < 96 ? 1 : 0, R = v == 0 ? 4 : v == 1 ? 1 : 2, TT = v == 2 ? 8 : 1;
        if (!fiq_[i][v] || !iqtab_) return false;
        CUresult e = klaunch(37, fiq_[i][v], (r + 8 * R - 1) / (8 * R), (un + TT - 1) / TT, 1, 256, 0, st_, ia);
        if (e) { static int warned = 0; if (warned++ < 3) fprintf(stderr, "[gpu] IQ matmul launch failed (%d), %s variant %d\n", (int)e, iq_name(i), v); }
        return e == 0;
    }
    // 2-8 tokens (draft checks): the single-token kernels' loads, the weights reused for every token
    if (n >= 2 && n <= 8 && kind < N_KINDS && !no_fuse("few")) {
        const int t = n <= 4 ? 0 : 1, big = r / (8 * 4) < 96 ? 0 : 1, rw = big ? 4 : 1;
        if (void* f = fmt_[kind][t][big]) {
            const bool ok = klaunch(36, f, (r + 8 * rw - 1) / (8 * rw), 1, 1, 256, 0, st_, args) == 0;
            if (g_prof) prof_end(20 + kind, t0);
            return ok;
        }
    }
    const bool one = n == 1 && fn1_[kind] && fns_[kind];
    const unsigned rpw = !one ? kRows : r / (8 * 4) < 96 ? 1 : 4;
    bool ok = klaunch(one ? 31 + kind : 36, one ? (rpw == 1 ? fns_[kind] : fn1_[kind]) : fn_[kind], (r + 8 * rpw - 1) / (8 * rpw), one ? 1 : (un + kTokTile - 1) / kTokTile, 1, 256, 0, st_, args) == 0;
    if (g_prof && kind < N_KINDS) prof_end(20 + kind, t0);
    return ok;
}


bool CudaTier::quantize_input(uint64_t dX, int n, int cols, bool same_x) {
    if ((size_t)n * cols > cap_q_ && !reserve_act((size_t)n * cols)) { qx_src_ = 0; return false; }
    if (same_x && qx_src_ == dX && qx_n_ == n && qx_cols_ == cols) return true;
    unsigned c = (unsigned)cols, un = (unsigned)n;
    void* qa[5] = {&dX, &xq_, &xd_, &xs_, &c};
    if (klaunch(30, quant_, c / 32, un, 1, 32, 0, st_, qa)) { qx_src_ = 0; return false; }
    qx_src_ = dX; qx_n_ = n; qx_cols_ = cols;
    return true;
}

bool CudaTier::norm_quant(uint64_t X, uint64_t T, uint64_t Wp, float res, uint64_t Wn, uint64_t XN, int n, int D, float eps) {
    void* fn = D <= 2048 ? fnormq_[0] : D <= 4096 ? fnormq_[1] : D <= 8192 ? fnormq_[2] : nullptr;
    if (!fn || D % 32 || no_fuse("normq")) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    if ((size_t)n * D > cap_q_ && !reserve_act((size_t)n * D)) { qx_src_ = 0; return false; }
    unsigned d = (unsigned)D, f = (T ? 1u : 0u) | (T && Wp ? 2u : 0u) | (XN ? 4u : 0u);
    void* a[12] = {&X, &T, &Wp, &Wn, &XN, &xq_, &xd_, &xs_, &d, &eps, &res, &f};
    if (klaunch(43, fn, (unsigned)n, 1, 1, 256, 0, st_, a)) { qx_src_ = 0; return false; }
    qx_src_ = XN; qx_n_ = n; qx_cols_ = D;
    return true;
}

bool CudaTier::qk_post(uint64_t Q, uint64_t K, uint64_t V, uint64_t bq, uint64_t bk, uint64_t bv, uint64_t qn, uint64_t kn, uint64_t cs,
                       uint64_t Kc, uint64_t Vc, uint64_t Ks, uint64_t Vs, uint64_t pos, int n, int nh, int nkv, int hd, int half, bool neox, bool rope, float eps) {
    if (!fqkpost_ || hd > 256 || no_fuse("qkpost")) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    unsigned unh = nh, unkv = nkv, uhd = hd, uhalf = half, f = (neox ? 1u : 0u) | (rope ? 2u : 0u);
    void* a[20] = {&Q, &K, &V, &bq, &bk, &bv, &qn, &kn, &cs, &Kc, &Vc, &Ks, &Vs, &pos, &unh, &unkv, &uhd, &uhalf, &eps, &f};
    return klaunch(44, fqkpost_, unh + 2 * unkv, (unsigned)n, 1, 256, 0, st_, a) == 0;
}

bool CudaTier::attn_comb_q(uint64_t PM, uint64_t PL, uint64_t PO, uint64_t O, int nh, int hd, int spl, int n) {
    if (!fcombq_ || hd % 32 || no_fuse("comb")) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    const int cols = nh * hd;
    if ((size_t)n * cols > cap_q_ && !reserve_act((size_t)n * cols)) { qx_src_ = 0; return false; }
    unsigned unh = nh, uhd = hd, us = spl;
    void* a[10] = {&PM, &PL, &PO, &O, &unh, &uhd, &us, &xq_, &xd_, &xs_};
    if (klaunch(45, fcombq_, unh, (unsigned)n, 1, uhd, 0, st_, a)) { qx_src_ = 0; return false; }
    qx_src_ = O; qx_n_ = n; qx_cols_ = cols;
    return true;
}

bool CudaTier::matmul_multi(int kind, int cnt, const uint64_t* W, const uint64_t* qoff, const int* rows, const uint64_t* dY, uint64_t dX, int cols, bool same_x) {
    if (kind < 0 || kind >= N_KINDS || cnt < 2 || cnt > 3 || no_fuse("multi")) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    int tot = 0;
    for (int i = 0; i < cnt; i++) tot += rows[i];
    const int v = tot / (8 * 4) < 96 ? 0 : 1, rpw = v ? 4 : 1;
    if (!fmm_[kind][v]) return false;
    if (!quantize_input(dX, 1, cols, same_x)) return false;
    kprof_shape(kind, tot, cols);
    uint64_t S[3], Q[3], Y[3]; unsigned R[3], cta[3];
    for (int i = 0; i < 3; i++) {
        const int j = i < cnt ? i : cnt - 1;
        S[i] = W[j]; Q[i] = W[j] + qoff[j]; Y[i] = dY[j]; R[i] = (unsigned)rows[j];
        cta[i] = i < cnt ? (R[i] + 8 * rpw - 1) / (8 * rpw) : 0;
    }
    unsigned c = (unsigned)cols, un = 1, b1 = cta[0], b2 = cnt == 3 ? cta[0] + cta[1] : 0xFFFFFFFFu;
    void* a[19] = {&S[0], &Q[0], &xq_, &xd_, &xs_, &Y[0], &c, &R[0], &un, &S[1], &Q[1], &Y[1], &R[1], &S[2], &Q[2], &Y[2], &R[2], &b1, &b2};
    return klaunch(31 + kind, fmm_[kind][v], cta[0] + cta[1] + cta[2], 1, 1, 256, 0, st_, a) == 0;
}

bool CudaTier::matmul_glu(int kind, uint64_t Wg, uint64_t qg, uint64_t Wu, uint64_t qu, uint64_t dX, int cols, int rows, uint64_t dY, bool gelu, bool same_x) {
    if (kind < 0 || kind >= N_KINDS || !fglu_[kind] || rows % 32 || no_fuse("glu")) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    if ((size_t)rows > cap_q_ && !reserve_act((size_t)rows)) { qx_src_ = 0; return false; }
    if (!quantize_input(dX, 1, cols, same_x)) return false;
    kprof_shape(kind, 2 * rows, cols);
    uint64_t Qg = Wg + qg, Qu = Wu + qu;
    unsigned c = (unsigned)cols, r = (unsigned)rows, un = 1, act = gelu ? 1u : 0u;
    void* a[15] = {&Wg, &Qg, &xq_, &xd_, &xs_, &dY, &c, &r, &un, &Wu, &Qu, &xq2_, &xd2_, &xs2_, &act};
    if (klaunch(31 + kind, fglu_[kind], r / 32, 1, 1, 256, 0, st_, a)) { qx_src_ = 0; return false; }
    std::swap(xq_, xq2_); std::swap(xd_, xd2_); std::swap(xs_, xs2_);   // the output's int8 copy is now the current input
    qx_src_ = dY; qx_n_ = 1; qx_cols_ = rows;
    return true;
}

bool CudaTier::matmul_experts(uint64_t W, uint64_t qoff, int kind, uint64_t ids, int slots, uint64_t dX, int xrows, int xstep, int cols, int R, uint64_t dY, bool same_x) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    const int iq = kind - K_IQ;
    if (iq >= 0 && iq < N_IQ ? !fiqx_[iq] || !iqtab_ : kind >= N_KINDS || !fe_[kind]) return false;
    if ((size_t)xrows * cols > cap_q_ && !reserve_act((size_t)xrows * cols)) return false;
    unsigned c = (unsigned)cols, r = (unsigned)R, xn = (unsigned)xrows, xs = (unsigned)xstep;
    void* qa[5] = {&dX, &xq_, &xd_, &xs_, &c};
    if (!(same_x && qx_src_ == dX && qx_n_ == xrows && qx_cols_ == cols)) {
        qx_src_ = 0;
        if (klaunch(39, quant_, c / 32, xn, 1, 32, 0, st_, qa)) return false;
        qx_src_ = dX; qx_n_ = xrows; qx_cols_ = cols;
    }
    uint64_t Q = W + qoff;
    if (iq >= 0 && iq < N_IQ) {
        uint64_t T = iqtab_;
        void* ia[10] = {&W, &T, &xq_, &xd_, &xs_, &dY, &c, &r, &ids, &xs};
        return klaunch(40, fiqx_[iq], (r + 7) / 8, (unsigned)slots, 1, 256, 0, st_, ia) == 0;
    }
    void* args[10] = {&W, &Q, &xq_, &xd_, &xs_, &dY, &c, &r, &ids, &xs};
    return klaunch(40, fe_[kind], (r + 7) / 8, (unsigned)slots, 1, 256, 0, st_, args) == 0;
}
bool CudaTier::topk(uint64_t logits, int E, int K, bool norm, float scale, uint64_t ids, uint64_t w) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    unsigned e = E, k = K, nm = norm ? 1 : 0;
    void* a[7] = {&logits, &e, &k, &nm, &scale, &ids, &w};
    return ftopk_ && klaunch(41, ftopk_, 1, 1, 1, 32, 0, st_, a) == 0;
}
bool CudaTier::moe_route(uint64_t logits, int n, int E, int K, bool norm, float scale, uint64_t ids, uint64_t w,
                         uint64_t off, uint64_t sorted_ids, uint64_t sorted_w, uint64_t inv) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    if (!ftopk_ || !fsort_ || E > 256) return false;
    unsigned e = E, k = K, nm = norm ? 1 : 0, nk = (unsigned)(n * K);
    void* a[7] = {&logits, &e, &k, &nm, &scale, &ids, &w};
    if (cuLaunchKernel(ftopk_, n, 1, 1, 32, 1, 1, 0, st_, a, nullptr)) return false;
    void* b[9] = {&ids, &w, &nk, &e, &k, &off, &sorted_ids, &sorted_w, &inv};
    return cuLaunchKernel(fsort_, 1, 1, 1, 1024, 1, 1, 0, st_, b, nullptr) == 0;
}
bool CudaTier::moe_combine(uint64_t X, uint64_t T, uint64_t inv, uint64_t w, int n, int K, int D) {
    if (!fmcomb_) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    unsigned k = K, d = D, tot = (unsigned)(n * D);
    void* a[7] = {&X, &T, &inv, &w, &k, &d, &tot};
    return klaunch(42, fmcomb_, (tot + 255) / 256, 1, 1, 256, 0, st_, a) == 0;
}

bool CudaTier::wsum(uint64_t X, uint64_t T, uint64_t w, int K, int D) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    unsigned k = K, d = D;
    void* a[5] = {&X, &T, &w, &k, &d};
    return fwsum_ && klaunch(42, fwsum_, (d + 255) / 256, 1, 1, 256, 0, st_, a) == 0;
}

uint64_t CudaTier::alloc_upload(const void* host, size_t bytes) {
    if (!ok_) return 0;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    CUdeviceptr p = 0;
    CUresult e = cuMemAlloc(&p, bytes);
    if (e) { fprintf(stderr, "[gpu] alloc %zu MB failed (%d)\n", bytes >> 20, e); return 0; }
    e = cuMemcpyHtoD(p, host, bytes);
    if (e) { fprintf(stderr, "[gpu] upload failed (%d)\n", e); cuMemFree(p); return 0; }
    return p;
}

// GGUF type ids (see gguf.h) -> converter mode
static int cv_mode(int gtype) {
    switch (gtype) { case 2: return 0; case 8: return 1; case 12: return 2; case 14: return 3; case 13: return 4; case 1: return 5; case 30: return 6; case 0: return 7;
                     case 3: return 8; case 6: return 9; case 7: return 10; }
    return -1;
}
bool CudaTier::iq_to_q8(uint64_t W, int kind, int cols, int rows, uint64_t S, uint64_t Q) {
    const int i = kind - K_IQ;
    if (i < 0 || i >= N_IQ || !fiqq8_[i] || !iqtab_) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    uint64_t T = iqtab_; unsigned c = cols, r = rows, blocks = (unsigned)(((size_t)rows * (cols / 32) + 255) / 256);
    void* a[6] = {&W, &T, &S, &Q, &c, &r};
    return cuLaunchKernel(fiqq8_[i], blocks, 1, 1, 256, 1, 1, 0, st_, a, nullptr) == 0;
}
bool CudaTier::can_load(int gtype) { return cv_mode(gtype) >= 0 || iq_index(gtype) >= 0; }
size_t CudaTier::gpu_bytes(int gtype, int rows, int cols) {
    if (iq_index(gtype) >= 0) return gtype_row_bytes(gtype, cols) * rows + 256;   // tail padding: the Q3_K prompt kernel reads up to 18 bytes past a block
    size_t nblk = (size_t)rows * (cols / 32);
    int m = cv_mode(gtype);
    if (m == 0) return (nblk * 2 + 255) / 256 * 256 + nblk * 16;
    if (m == 2) return (nblk / 8 * 20 + 255) / 256 * 256 + nblk * 16;
    if (m == 8) return (nblk * 4 + 255) / 256 * 256 + nblk * 16;
    if (m == 3) return (nblk * 4 + 255) / 256 * 256 + (nblk + 1) / 2 * 48;
    return (nblk * 2 + 255) / 256 * 256 + nblk * 32;
}

uint64_t CudaTier::load_weight(void* file, uint64_t off, size_t nbytes, int gtype, int rows, int cols, int& kind, uint64_t& qoff) {
    if (iq_index(gtype) >= 0) {   // IQ: the GGUF blocks go to VRAM as they are
        if (!ok_ || cols % 256 && gtype != GT_IQ4_NL && gtype != GT_MXFP4 || nbytes != gtype_row_bytes(gtype, cols) * rows) return 0;
        kind = K_IQ + iq_index(gtype); qoff = 0;
        uint64_t dst = alloc(nbytes + 256);   // tail padding (gpu_bytes)
        if (!dst) return 0;
        std::lock_guard<std::recursive_mutex> l(m_);
        cuCtxSetCurrent(ctx_);
        if (!pin_[0] && cuMemHostAlloc(&pin_[0], 8u << 20, 0)) pin_[0] = nullptr;
        if (!pin_[0]) { cuMemFree(dst); return 0; }
        for (size_t done = 0; done < nbytes;) {
            DWORD want = (DWORD)std::min<size_t>(8u << 20, nbytes - done), got = 0;
            OVERLAPPED ov{}; uint64_t pos = off + done; ov.Offset = (DWORD)pos; ov.OffsetHigh = (DWORD)(pos >> 32);
            if (!ReadFile((HANDLE)file, pin_[0], want, &got, &ov) || got != want || cuMemcpyHtoD(dst + done, pin_[0], want)) { cuMemFree(dst); return 0; }
            done += want;
        }
        return dst;
    }
    const int mode = cv_mode(gtype);
    if (!ok_ || mode < 0 || !cv_[mode] || cols % 32) return 0;
    static const int usrc[11] = {18, 34, 144, 210, 176, 64, 64, 128, 20, 22, 24}, ublk[11] = {1, 1, 8, 8, 8, 1, 1, 1, 1, 1, 1};
    const size_t kChunk = 8u << 20;
    const size_t nblk = (size_t)rows * (cols / 32), units = nblk / ublk[mode];
    if (units * usrc[mode] != nbytes) return 0;
    const bool q4m = mode == 2 || mode == 8;
    kind = mode == 0 ? K_Q4_0 : mode == 2 ? K_Q4K : q4m ? K_Q4M : mode == 3 ? K_Q6 : K_Q8_0;
    qoff = (scale_bytes(kind, nblk) + 255) / 256 * 256;
    uint64_t dst = alloc(gpu_bytes(gtype, rows, cols));
    if (!dst) return 0;
    {
        std::lock_guard<std::recursive_mutex> l(m_);
        cuCtxSetCurrent(ctx_);
        for (int i = 0; i < kSlots; i++) {
            if (!pin_[i] && cuMemHostAlloc(&pin_[i], kChunk, 0)) pin_[i] = nullptr;
            if (!ev_[i]) cuEventCreate(&ev_[i], 2);
            if (!raw_[i] && cuMemAlloc(&raw_[i], kChunk)) raw_[i] = 0;
            if (!pin_[i] || !raw_[i]) { cuMemFree(dst); return 0; }
        }
        if (!up_) { cuMemFree(dst); return 0; }
    }
    uint64_t S = dst, Q = dst + qoff, M = dst + nblk * 2;
    // Pipeline: up to kSlots chunk reads in flight (queue depth for SSDs, parallel copies out of the
    // OS cache when warm) while earlier chunks upload and convert on the GPU.
    const size_t per = kChunk / usrc[mode], nchunks = (units + per - 1) / per;
    auto read_chunk = [this, file, off, per, units, mode](size_t c, int slot) -> bool {
        size_t u0 = c * per, bytes = std::min(per, units - u0) * usrc[mode], done = 0;
        uint64_t pos = off + u0 * usrc[mode];
        while (done < bytes) {
            OVERLAPPED ov{}; ov.Offset = (DWORD)(pos + done); ov.OffsetHigh = (DWORD)((pos + done) >> 32);
            DWORD got = 0;
            if (!ReadFile((HANDLE)file, (char*)pin_[slot] + done, (DWORD)(bytes - done), &got, &ov) || !got) return false;
            done += got;
        }
        return true;
    };
    std::future<bool> rd[kSlots];
    for (size_t c = 0; c < nchunks && c < (size_t)kSlots; c++) {
        { std::lock_guard<std::recursive_mutex> l(m_); cuCtxSetCurrent(ctx_); cuEventSynchronize(ev_[c]); }
        rd[c] = std::async(std::launch::async, read_chunk, c, (int)c);
    }
    bool ok = true;
    for (size_t c = 0; c < nchunks; c++) {
        const int i = (int)(c % kSlots);
        ok = rd[i].get() && ok;
        if (!ok) continue;   // drain the remaining reads before bailing out
        size_t u0 = c * per, nu = std::min(per, units - u0), bytes = nu * usrc[mode];
        {
            std::lock_guard<std::recursive_mutex> l(m_);
            cuCtxSetCurrent(ctx_);
            unsigned N = (unsigned)(nu * ublk[mode]), B0 = (unsigned)(u0 * ublk[mode]);
            void* a[6] = {&raw_[i], &S, &Q, &M, &N, &B0};
            ok = cuMemcpyHtoDAsync(raw_[i], pin_[i], bytes, up_) == 0 && cuEventRecord(ev_[i], up_) == 0 &&
                 cuLaunchKernel(cv_[mode], (N + 7) / 8, 1, 1, 256, 1, 1, 0, up_, a, nullptr) == 0;
        }
        size_t nx = c + kSlots;
        if (ok && nx < nchunks) {
            // the slot's pinned buffer is free once its copy finished; the GPU side keeps going meanwhile
            { std::lock_guard<std::recursive_mutex> l(m_); cuCtxSetCurrent(ctx_); cuEventSynchronize(ev_[i]); }
            rd[i] = std::async(std::launch::async, read_chunk, nx, i);
        }
    }
    for (auto& f : rd) if (f.valid()) f.wait();
    {
        std::lock_guard<std::recursive_mutex> l(m_);
        cuCtxSetCurrent(ctx_);
        if (cuStreamSynchronize(up_)) ok = false;
    }
    if (!ok) { free(dst); return 0; }
    return dst;
}

// Prompts through a layer kept in RAM: its raw GGUF blocks are copied out of the mapping into pinned buffers (a few
// chunks at once, on worker threads), uploaded and converted on the upload stream, straight into dst. Returns once
// every chunk is queued; stage_event() orders the compute stream after them.
bool CudaTier::stage_weight(const uint8_t* src, size_t nbytes, int gtype, int rows, int cols, uint64_t dst, int& kind, uint64_t& qoff, bool direct) {
    const size_t kChunk = 8u << 20;
    const bool iq = iq_index(gtype) >= 0;
    const int mode = iq ? -1 : cv_mode(gtype);
    static const int usrc[11] = {18, 34, 144, 210, 176, 64, 64, 128, 20, 22, 24}, ublk[11] = {1, 1, 8, 8, 8, 1, 1, 1, 1, 1, 1};
    size_t per, units, nblk = 0;
    uint64_t S = 0, Q = 0, M = 0;
    if (iq) {
        if (!ok_ || cols % 256 && gtype != GT_IQ4_NL && gtype != GT_MXFP4 || nbytes != gtype_row_bytes(gtype, cols) * rows) return false;
        kind = K_IQ + iq_index(gtype); qoff = 0;
        per = kChunk; units = nbytes;   // bytes, copied as they are
    } else {
        if (!ok_ || mode < 0 || !cv_[mode] || cols % 32) return false;
        nblk = (size_t)rows * (cols / 32); units = nblk / ublk[mode];
        if (units * usrc[mode] != nbytes) return false;
        const bool q4m = mode == 2 || mode == 8;
        kind = mode == 0 ? K_Q4_0 : mode == 2 ? K_Q4K : q4m ? K_Q4M : mode == 3 ? K_Q6 : K_Q8_0;
        qoff = (scale_bytes(kind, nblk) + 255) / 256 * 256;
        S = dst; Q = dst + qoff; M = dst + nblk * 2;
        per = kChunk / usrc[mode];
    }
    {
        std::lock_guard<std::recursive_mutex> l(m_);
        cuCtxSetCurrent(ctx_);
        for (int i = 0; i < kSlots; i++) {
            if (!pin_[i] && cuMemHostAlloc(&pin_[i], kChunk, 0)) pin_[i] = nullptr;
            if (!ev_[i]) cuEventCreate(&ev_[i], 2);
            if (!raw_[i] && cuMemAlloc(&raw_[i], kChunk)) raw_[i] = 0;
            if (!pin_[i] || !raw_[i]) return false;
        }
        if (!up_) return false;
    }
    const size_t usz = iq ? 1 : usrc[mode], nchunks = (units + per - 1) / per;
    if (direct) {   // the source is registered with the driver: the GPU copies straight out of it, no CPU copy
        std::lock_guard<std::recursive_mutex> l(m_);
        cuCtxSetCurrent(ctx_);
        if (iq) return cuMemcpyHtoDAsync(dst, src, nbytes, up_) == 0;
        for (size_t ch = 0; ch < nchunks; ch++) {   // raw_ slots are reused in order on the same stream
            const int i = (int)(ch % kSlots);
            const size_t u0 = ch * per, nu = std::min(per, units - u0), bytes = nu * usz;
            unsigned N = (unsigned)(nu * ublk[mode]), B0 = (unsigned)(u0 * ublk[mode]);
            void* a[6] = {&raw_[i], &S, &Q, &M, &N, &B0};
            if (cuMemcpyHtoDAsync(raw_[i], src + u0 * usz, bytes, up_) || cuLaunchKernel(cv_[mode], (N + 7) / 8, 1, 1, 256, 1, 1, 0, up_, a, nullptr)) return false;
        }
        return true;
    }
    auto copy_chunk = [this, src, per, units, usz](size_t ch, int slot) {
        const size_t u0 = ch * per, bytes = std::min(per, units - u0) * usz;
        memcpy(pin_[slot], src + u0 * usz, bytes);
    };
    std::future<void> cp[kSlots];
    for (size_t ch = 0; ch < nchunks && ch < (size_t)kSlots; ch++) {
        { std::lock_guard<std::recursive_mutex> l(m_); cuCtxSetCurrent(ctx_); cuEventSynchronize(ev_[ch]); }
        cp[ch] = std::async(std::launch::async, copy_chunk, ch, (int)ch);
    }
    bool ok = true;
    for (size_t ch = 0; ch < nchunks; ch++) {
        const int i = (int)(ch % kSlots);
        cp[i].get();
        const size_t u0 = ch * per, nu = std::min(per, units - u0), bytes = nu * usz;
        if (ok) {
            std::lock_guard<std::recursive_mutex> l(m_);
            cuCtxSetCurrent(ctx_);
            if (iq) ok = cuMemcpyHtoDAsync(dst + u0, pin_[i], bytes, up_) == 0 && cuEventRecord(ev_[i], up_) == 0;
            else {
                unsigned N = (unsigned)(nu * ublk[mode]), B0 = (unsigned)(u0 * ublk[mode]);
                void* a[6] = {&raw_[i], &S, &Q, &M, &N, &B0};
                ok = cuMemcpyHtoDAsync(raw_[i], pin_[i], bytes, up_) == 0 && cuEventRecord(ev_[i], up_) == 0 &&
                     cuLaunchKernel(cv_[mode], (N + 7) / 8, 1, 1, 256, 1, 1, 0, up_, a, nullptr) == 0;
            }
        }
        const size_t nx = ch + kSlots;
        if (nx < nchunks) {   // the pinned buffer is free again once its copy to the GPU is done
            { std::lock_guard<std::recursive_mutex> l(m_); cuCtxSetCurrent(ctx_); cuEventSynchronize(ev_[i]); }
            cp[i] = std::async(std::launch::async, copy_chunk, nx, i);
        }
    }
    for (auto& f : cp) if (f.valid()) f.wait();
    return ok;
}

bool CudaTier::host_register(void* p, size_t bytes) {   // read-only: the model file's mapping
    if (!ok_ || !cuMemHostRegister || getenv("ITHACA_NO_HOSTREG")) return false;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    return cuMemHostRegister(p, bytes, 0x08 /*READ_ONLY*/) == 0;
}
void CudaTier::host_unregister(void* p) {
    if (!ok_ || !cuMemHostUnregister) return;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    cuMemHostUnregister(p);
}

// Staging slots k < 4: the upload stream marks a slot's weights ready, the compute stream marks it read.
bool CudaTier::stage_event(int k, bool up, bool record) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    if (!cuStreamWaitEvent || !up_ || k < 0 || k >= 4) return false;
    void*& e = up ? evU_[k] : evC_[k];
    if (!e && cuEventCreate(&e, 2)) { e = nullptr; return false; }
    if (record) return cuEventRecord(e, up ? up_ : st_) == 0;
    return cuStreamWaitEvent(up ? st_ : up_, e, 0) == 0;   // the other stream waits for it
}

void CudaTier::free(uint64_t p) {
    if (!ok_ || !p) return;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    cuMemFree(p);
}
size_t CudaTier::alloc_size(uint64_t p) {
    if (!ok_ || !p || !cuMemGetAddressRange) return 0;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    CUdeviceptr base = 0; size_t n = 0;
    return cuMemGetAddressRange(&base, &n, p) == 0 && base == p ? n : 0;
}
void* CudaTier::host_alloc(size_t bytes) {
    if (!ok_ || !cuMemFreeHost) return nullptr;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    void* h = nullptr;
    return cuMemHostAlloc(&h, bytes, 0) == 0 ? h : nullptr;
}
void CudaTier::host_free(void* p) {
    if (!ok_ || !p || !cuMemFreeHost) return;
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    cuMemFreeHost(p);
}

bool CudaTier::matmul(uint64_t W, uint64_t qoff, int kind, const float* X, int n, int cols, int rows, float* Y) {
    std::lock_guard<std::recursive_mutex> l(m_);
    cuCtxSetCurrent(ctx_);
    size_t bx = (size_t)n * cols * 4, by = (size_t)n * rows * 4;
    if (bx > cap_x_) { if (dx_) cuMemFree(dx_); cap_x_ = 0; if (cuMemAlloc(&dx_, bx)) return false; cap_x_ = bx; }
    if (by > cap_y_) { if (dy_) cuMemFree(dy_); cap_y_ = 0; if (cuMemAlloc(&dy_, by)) return false; cap_y_ = by; }
    if (cuMemcpyHtoDAsync(dx_, X, bx, st_)) return false;
    if (!matmul_dev(W, qoff, kind, dx_, n, cols, rows, dy_)) return false;
    return cuMemcpyDtoHAsync(Y, dy_, by, st_) == 0 && cuStreamSynchronize(st_) == 0;
}
