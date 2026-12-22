// Bit-packed intersection counts and permutation nulls. Masks are stored per row, padded to 64-bit words.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static inline int64_t popcount_and(const uint64_t *a, const uint64_t *b, int64_t w) {
    const __m256i table = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4), low = _mm256_set1_epi8(15);
    __m256i total = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i + 4 <= w; i += 4) {
        __m256i v = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(a + i)), _mm256_loadu_si256((const __m256i *)(b + i)));
        __m256i n = _mm256_add_epi8(_mm256_shuffle_epi8(table, _mm256_and_si256(v, low)), _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(v, 4), low)));
        total = _mm256_add_epi64(total, _mm256_sad_epu8(n, _mm256_setzero_si256()));
    }
    int64_t out = _mm256_extract_epi64(total, 0) + _mm256_extract_epi64(total, 1) + _mm256_extract_epi64(total, 2) + _mm256_extract_epi64(total, 3);
    for (; i < w; i++) out += __builtin_popcountll(a[i] & b[i]);
    return out;
}

// values[j][n][h][w] against limits[j]: bit = value > limit (strict) or >= limit. out[j][n][h * words]
void pack(const float *values, const float *limits, int64_t j, int64_t n, int64_t h, int64_t w, int strict, uint64_t *out) {
    int64_t words = (w + 63) / 64;
#pragma omp parallel for collapse(2) schedule(static)
    for (int64_t a = 0; a < j; a++)
        for (int64_t row = 0; row < n * h; row++) {
            const float *v = values + (a * n * h + row) * w;
            uint64_t *o = out + (a * n * h + row) * words;
            float t = limits[a];
            for (int64_t q = 0; q < words; q++) {
                uint64_t bits = 0;
                int64_t stop = w - q * 64 < 64 ? w - q * 64 : 64;
                int64_t i = 0;
                __m256 limit = _mm256_set1_ps(t);
                for (; i + 8 <= stop; i += 8) {
                    __m256 x = _mm256_loadu_ps(v + q * 64 + i);
                    bits |= (uint64_t)(uint32_t)_mm256_movemask_ps(strict ? _mm256_cmp_ps(x, limit, _CMP_GT_OQ) : _mm256_cmp_ps(x, limit, _CMP_GE_OQ)) << i;
                }
                for (; i < stop; i++) bits |= (uint64_t)(strict ? v[q * 64 + i] > t : v[q * 64 + i] >= t) << i;
                o[q] = bits;
            }
        }
}

void popcounts(const uint64_t *masks, int64_t rows, int64_t w, int64_t *out) {
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; r++) out[r] = popcount_and(masks + r * w, masks + r * w, w);
}

// Pixels within `band` 4-connected steps of the outside: mask minus its iterated erosion.
void border(const uint64_t *masks, int64_t rows, int64_t h, int64_t words, int64_t width, int64_t band, uint64_t *out) {
    uint64_t last = width % 64 ? (1ULL << (width % 64)) - 1 : ~0ULL;
#pragma omp parallel
    {
        uint64_t *x = malloc(h * words * 8), *y = malloc(h * words * 8);
#pragma omp for schedule(static)
        for (int64_t r = 0; r < rows; r++) {
            const uint64_t *m = masks + r * h * words;
            for (int64_t i = 0; i < h * words; i++) x[i] = m[i];
            for (int64_t b = 0; b < band; b++) {
                for (int64_t i = 0; i < h; i++)
                    for (int64_t q = 0; q < words; q++) {
                        uint64_t c = x[i * words + q], up = i ? x[(i - 1) * words + q] : 0, down = i + 1 < h ? x[(i + 1) * words + q] : 0;
                        uint64_t left = (c << 1) | (q ? x[i * words + q - 1] >> 63 : 0), right = (c >> 1) | (q + 1 < words ? x[i * words + q + 1] << 63 : 0);
                        y[i * words + q] = c & up & down & left & right & (q + 1 == words ? last : ~0ULL);
                    }
                uint64_t *swap = x; x = y; y = swap;
            }
            for (int64_t i = 0; i < h * words; i++) out[r * h * words + i] = m[i] & ~x[i];
        }
        free(x); free(y);
    }
}

// out[j][t][s][c] = |B[j][(c)][t] & M[s][c]|; `paired` selects one activation mask per concept (B has a concept axis).
void cross_counts(const uint64_t *B, const uint64_t *M, int64_t j, int64_t n, int64_t ns, int64_t c, int64_t w, int paired, int32_t *out) {
#pragma omp parallel
    {
        int32_t *list = malloc(w * sizeof(int32_t));
#pragma omp for collapse(2) schedule(dynamic, 4)
        for (int64_t a = 0; a < j; a++)
            for (int64_t t = 0; t < n; t++)
                for (int64_t k = 0; k < (paired ? c : 1); k++) {
                    const uint64_t *b = paired ? B + ((a * c + k) * n + t) * w : B + (a * n + t) * w;
                    int64_t filled = 0;
                    for (int64_t i = 0; i < w; i++) if (b[i]) list[filled++] = i;
                    for (int64_t s = 0; s < ns; s++)
                        for (int64_t e = paired ? k : 0; e < (paired ? k + 1 : c); e++) {
                            const uint64_t *m = M + (s * c + e) * w;
                            int64_t total = 0;
                            if (filled * 3 < w) for (int64_t i = 0; i < filled; i++) total += __builtin_popcountll(b[list[i]] & m[list[i]]);
                            else total = popcount_and(b, m, w);
                            out[((a * n + t) * ns + s) * c + e] = total;
                        }
                }
        free(list);
    }
}

// Null of S[c] = sum_t cross[t][perm[t]][c], turned into IoU = S / (size[c] - S) with size = act + conc, or kept as a sum (as_iou = 0).
// out[j][c][4] = observed, null mean, null SD, number of permutations at least as large as the observed value.
#define NULL_TEST(NAME, TYPE, ACC)                                                                                           \
    void NAME(const TYPE *cross, const int32_t *perms, const double *size, int64_t j, int64_t n, int64_t c, int64_t p, int as_iou, double *out) { \
        _Pragma("omp parallel for schedule(dynamic, 1)")                                                                     \
        for (int64_t a = 0; a < j; a++) {                                                                                    \
            const TYPE *x = cross + a * n * n * c;                                                                           \
            ACC sum[c];                                                                                                      \
            double mean[c], square[c], count[c], observed[c];                                                                \
            for (int64_t e = 0; e < c; e++) { mean[e] = square[e] = count[e] = 0; sum[e] = 0; }                              \
            for (int64_t t = 0; t < n; t++) for (int64_t e = 0; e < c; e++) sum[e] += x[(t * n + t) * c + e];                \
            for (int64_t e = 0; e < c; e++) { double u = size[a * c + e] - sum[e]; observed[e] = as_iou ? (u > 0 ? sum[e] / u : 0) : sum[e]; } \
            for (int64_t q = 0; q < p; q++) {                                                                                \
                for (int64_t e = 0; e < c; e++) sum[e] = 0;                                                                  \
                for (int64_t t = 0; t < n; t++) {                                                                            \
                    const TYPE *row = x + (t * n + perms[q * n + t]) * c;                                                    \
                    for (int64_t e = 0; e < c; e++) sum[e] += row[e];                                                        \
                }                                                                                                            \
                for (int64_t e = 0; e < c; e++) {                                                                            \
                    double u = size[a * c + e] - sum[e], v = as_iou ? (u > 0 ? sum[e] / u : 0) : sum[e], d = v - observed[e]; \
                    mean[e] += d; square[e] += d * d; count[e] += d >= -1e-6 * (as_iou ? 1 : fabs(observed[e]) + 1e-3);      \
                }                                                                                                            \
            }                                                                                                                \
            for (int64_t e = 0; e < c; e++) {                                                                                \
                double m = mean[e] / p, var = square[e] / p - m * m, *o = out + (a * c + e) * 4;                             \
                o[0] = observed[e]; o[1] = observed[e] + m; o[2] = sqrt(var > 0 ? var : 0); o[3] = count[e];                 \
            }                                                                                                                \
        }                                                                                                                    \
    }
NULL_TEST(null_counts, int32_t, int64_t)
NULL_TEST(null_sums, float, double)
