// CPU dot products for the K-quants (Q2_K .. Q6_K) straight from their 256-value blocks, against activations
// quantized to int8 in the same 256-blocks (BQ8K, with the sum of every 16 values for the "minus min" terms).
// Integer multiply-adds (AVX2) per block, one float multiply per block: several times faster than expanding each
// weight row to floats first. Block layouts as in dequant_row (quant.cpp).
#include "quant.h"
#include "gguf.h"
#include <cstring>
#include <cmath>

static inline uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }

void quantize_act_k(const float* x, BQ8K* y, int n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / 256; b++, x += 256) {
        __m256 mx = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 8) mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + j)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4), d = amax / 127.f, id = d ? 1.f / d : 0.f;
        y[b].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        for (int j = 0; j < 256; j += 32) {   // 32 values -> 32 int8 (packs keep the order once permuted back)
            __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j), vid));
            __m256i bq = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j + 8), vid));
            __m256i c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j + 16), vid));
            __m256i e = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j + 24), vid));
            __m256i ab = _mm256_packs_epi32(a, bq), ce = _mm256_packs_epi32(c, e);
            __m256i q = _mm256_packs_epi16(ab, ce);
            q = _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256((__m256i*)(y[b].qs + j), q);
        }
        for (int g = 0; g < 16; g++) { int s = 0; for (int i = 0; i < 16; i++) s += y[b].qs[g * 16 + i]; y[b].bsums[g] = (int16_t)s; }
    }
}

static inline int hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
// sum over the 32 bytes of q (unsigned, < 64) * y (signed): 16 int16 pair sums, times one scale per 16 lanes
static inline __m256i qdot(__m256i q, const int8_t* y, __m256i scales16) {
    const __m256i p = _mm256_maddubs_epi16(q, _mm256_loadu_si256((const __m256i*)y));
    return _mm256_madd_epi16(p, scales16);
}
static inline __m256i sc2(int lo, int hi) { return _mm256_set_m128i(_mm_set1_epi16((short)hi), _mm_set1_epi16((short)lo)); }

static inline void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static float dot_q4_k(const uint8_t* w, const BQ8K* y, int nb) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    float acc = 0;
    for (int b = 0; b < nb; b++, w += 144) {
        const float d = h2f(rd16(w)) * y[b].d, dmin = h2f(rd16(w + 2)) * y[b].d;
        const uint8_t* sc = w + 4; const uint8_t* q = w + 16; const int8_t* yq = y[b].qs;
        __m256i s = _mm256_setzero_si256(); int mins = 0;
        for (int j = 0; j < 4; j++, q += 32) {
            int a0, m0, a1, m1; scale_min_k4(2 * j, sc, a0, m0); scale_min_k4(2 * j + 1, sc, a1, m1);
            const __m256i v = _mm256_loadu_si256((const __m256i*)q);
            s = _mm256_add_epi32(s, qdot(_mm256_and_si256(v, m4), yq + 64 * j, _mm256_set1_epi16((short)a0)));
            s = _mm256_add_epi32(s, qdot(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), yq + 64 * j + 32, _mm256_set1_epi16((short)a1)));
            mins += m0 * (y[b].bsums[4 * j] + y[b].bsums[4 * j + 1]) + m1 * (y[b].bsums[4 * j + 2] + y[b].bsums[4 * j + 3]);
        }
        acc += d * hsum_i32(s) - dmin * mins;
    }
    return acc;
}

static float dot_q5_k(const uint8_t* w, const BQ8K* y, int nb) {
    const __m256i m4 = _mm256_set1_epi8(0xF), sixteen = _mm256_set1_epi8(16);
    float acc = 0;
    for (int b = 0; b < nb; b++, w += 176) {
        const float d = h2f(rd16(w)) * y[b].d, dmin = h2f(rd16(w + 2)) * y[b].d;
        const uint8_t* sc = w + 4; const uint8_t* ql = w + 48; const int8_t* yq = y[b].qs;
        const __m256i qh = _mm256_loadu_si256((const __m256i*)(w + 16));
        __m256i s = _mm256_setzero_si256(); int mins = 0;
        for (int j = 0; j < 4; j++, ql += 32) {
            int a0, m0, a1, m1; scale_min_k4(2 * j, sc, a0, m0); scale_min_k4(2 * j + 1, sc, a1, m1);
            const __m256i v = _mm256_loadu_si256((const __m256i*)ql);
            const __m256i b0 = _mm256_set1_epi8((char)(1 << (2 * j))), b1 = _mm256_set1_epi8((char)(2 << (2 * j)));
            const __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b0), b0), sixteen);
            const __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b1), b1), sixteen);
            s = _mm256_add_epi32(s, qdot(_mm256_or_si256(_mm256_and_si256(v, m4), h0), yq + 64 * j, _mm256_set1_epi16((short)a0)));
            s = _mm256_add_epi32(s, qdot(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), h1), yq + 64 * j + 32, _mm256_set1_epi16((short)a1)));
            mins += m0 * (y[b].bsums[4 * j] + y[b].bsums[4 * j + 1]) + m1 * (y[b].bsums[4 * j + 2] + y[b].bsums[4 * j + 3]);
        }
        acc += d * hsum_i32(s) - dmin * mins;
    }
    return acc;
}

static float dot_q6_k(const uint8_t* w, const BQ8K* y, int nb) {
    const __m256i m4 = _mm256_set1_epi8(0xF), m3 = _mm256_set1_epi8(0x30);
    float acc = 0;
    for (int b = 0; b < nb; b++, w += 210) {
        const float d = h2f(rd16(w + 208)) * y[b].d;
        const int8_t* scs = (const int8_t*)(w + 192); const int8_t* yq = y[b].qs;
        __m256i s = _mm256_setzero_si256(); int off = 0;
        for (int h = 0; h < 2; h++) {
            const __m256i l0 = _mm256_loadu_si256((const __m256i*)(w + 64 * h)), l1 = _mm256_loadu_si256((const __m256i*)(w + 64 * h + 32));
            const __m256i qh = _mm256_loadu_si256((const __m256i*)(w + 128 + 32 * h));
            const int8_t* sc = scs + 8 * h; const int8_t* yy = yq + 128 * h;
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m3));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m3));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_and_si256(qh, m3));
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m3));
            s = _mm256_add_epi32(s, qdot(q1, yy, sc2(sc[0], sc[1])));
            s = _mm256_add_epi32(s, qdot(q2, yy + 32, sc2(sc[2], sc[3])));
            s = _mm256_add_epi32(s, qdot(q3, yy + 64, sc2(sc[4], sc[5])));
            s = _mm256_add_epi32(s, qdot(q4, yy + 96, sc2(sc[6], sc[7])));
            for (int g = 0; g < 8; g++) off += sc[g] * y[b].bsums[8 * h + g];   // the -32 of every value
        }
        acc += d * (hsum_i32(s) - 32 * off);
    }
    return acc;
}

static float dot_q3_k(const uint8_t* w, const BQ8K* y, int nb) {
    const __m256i m2 = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4);
    float acc = 0;
    for (int b = 0; b < nb; b++, w += 110) {
        const float d = h2f(rd16(w + 108)) * y[b].d;
        uint32_t a[4]; memcpy(a, w + 96, 12);
        const uint32_t t = a[2];
        a[2] = ((a[0] >> 4) & 0x0f0f0f0f) | (((t >> 4) & 0x03030303) << 4);
        a[3] = ((a[1] >> 4) & 0x0f0f0f0f) | (((t >> 6) & 0x03030303) << 4);
        a[0] = (a[0] & 0x0f0f0f0f) | (((t >> 0) & 0x03030303) << 4);
        a[1] = (a[1] & 0x0f0f0f0f) | (((t >> 2) & 0x03030303) << 4);
        const int8_t* sc = (const int8_t*)a; const int8_t* yq = y[b].qs;
        const __m256i hm = _mm256_loadu_si256((const __m256i*)w);
        __m256i s = _mm256_setzero_si256(); int off = 0;
        for (int h = 0; h < 2; h++) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(w + 32 + 32 * h));
            for (int k = 0; k < 4; k++) {
                const int is = 8 * h + 2 * k;
                const __m256i bit = _mm256_set1_epi8((char)(1 << (4 * h + k)));
                const __m256i hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), bit), four);   // set high bit: +4
                const __m256i qv = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 2 * k), m2), hb);      // 0..7, the value + 4
                s = _mm256_add_epi32(s, qdot(qv, yq + 128 * h + 32 * k, sc2(sc[is] - 32, sc[is + 1] - 32)));
                off += (sc[is] - 32) * y[b].bsums[is] + (sc[is + 1] - 32) * y[b].bsums[is + 1];
            }
        }
        acc += d * (hsum_i32(s) - 4 * off);
    }
    return acc;
}

static float dot_q2_k(const uint8_t* w, const BQ8K* y, int nb) {
    const __m256i m2 = _mm256_set1_epi8(3);
    float acc = 0;
    for (int b = 0; b < nb; b++, w += 84) {
        const float d = h2f(rd16(w + 80)) * y[b].d, dmin = h2f(rd16(w + 82)) * y[b].d;
        const int8_t* yq = y[b].qs;
        __m256i s = _mm256_setzero_si256(); int mins = 0;
        for (int h = 0; h < 2; h++) {
            const __m256i q = _mm256_loadu_si256((const __m256i*)(w + 16 + 32 * h));
            for (int k = 0; k < 4; k++) {
                const int is = 8 * h + 2 * k;
                const __m256i qv = _mm256_and_si256(_mm256_srli_epi16(q, 2 * k), m2);
                s = _mm256_add_epi32(s, qdot(qv, yq + 128 * h + 32 * k, sc2(w[is] & 15, w[is + 1] & 15)));
                mins += (w[is] >> 4) * y[b].bsums[is] + (w[is + 1] >> 4) * y[b].bsums[is + 1];
            }
        }
        acc += d * hsum_i32(s) - dmin * mins;
    }
    return acc;
}

bool has_dot_k(int type) { return type == GT_Q2_K || type == GT_Q3_K || type == GT_Q4_K || type == GT_Q5_K || type == GT_Q6_K; }

float dot_k(int type, const uint8_t* w, const BQ8K* y, int nb) {
    switch (type) {
    case GT_Q4_K: return dot_q4_k(w, y, nb);
    case GT_Q5_K: return dot_q5_k(w, y, nb);
    case GT_Q6_K: return dot_q6_k(w, y, nb);
    case GT_Q3_K: return dot_q3_k(w, y, nb);
    case GT_Q2_K: return dot_q2_k(w, y, nb);
    }
    return 0;
}

// exp for 8 floats: 2^(x log2 e) split into 2^integer (exponent bits) * 2^fraction (degree-6 polynomial, ~1e-7 relative)
static inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    const __m256 t = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f));
    const __m256 fi = _mm256_floor_ps(t), f = _mm256_sub_ps(t, fi);
    __m256 p = _mm256_set1_ps(1.535336188319500e-4f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.339887440266574e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.618437357674640e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.550332471162809e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.402264791363012e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.931472028550421e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fi), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

// g = act(g) * u with act = SiLU or tanh-GELU (as x * sigmoid(2u)), 8 at a time
void act_mul(float* g, const float* u, size_t n, bool gelu) {
    size_t i = 0;
    const __m256 one = _mm256_set1_ps(1.f);
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(g + i);
        __m256 z = x;   // sigmoid argument
        if (gelu) z = _mm256_mul_ps(_mm256_set1_ps(1.5957691216f), _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(x, x), x), _mm256_set1_ps(0.044715f), x));
        const __m256 sg = _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), z))));
        _mm256_storeu_ps(g + i, _mm256_mul_ps(_mm256_mul_ps(x, sg), _mm256_loadu_ps(u + i)));
    }
    for (; i < n; i++) {
        const float x = g[i], z = gelu ? 1.5957691216f * (x + 0.044715f * x * x * x) : x;
        g[i] = x / (1.f + std::exp(-z)) * u[i];
    }
}

// x[i] = exp(x[i] - m) for the softmax, returning the sum
float exp_sub(float* x, int n, float m) {
    const __m256 vm = _mm256_set1_ps(m);
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) { const __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm)); _mm256_storeu_ps(x + i, e); acc = _mm256_add_ps(acc, e); }
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4)); s4 = _mm_add_ss(s4, _mm_movehdup_ps(s4));
    float sum = _mm_cvtss_f32(s4);
    for (; i < n; i++) { x[i] = std::exp(x[i] - m); sum += x[i]; }
    return sum;
}
