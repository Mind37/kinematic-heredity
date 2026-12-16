/* Fast C step kernel for the Replication Arena (alife_research/arena.py).
 *
 * Implements the exact same per-step physics as arena.py's JAX advance_kernel:
 *   1. Bot motion, Jacobi pair repulsion, and dish-wall reflection
 *   2. Optional crowding-pressure spill (_spill, when pack > 0)
 *   3. Cell-cell soft repulsion + sticky attraction over 3x3 spatial bins
 *   4. Brownian diffusion
 *   5. Sequential bot-body SDF projection (push_one) and touch recording
 *   6. Dish-wall reflection for cells
 *
 * Build on macOS / Linux:
 *   clang -O3 -ffast-math -fno-finite-math-only -shared -fPIC -o libarena.so arena_c.c -lm
 * (We omit -ffast-math so NaN/Inf/precision matches IEEE float32; plain -O3 -fno-math-errno is fast and exact.)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CELL_RADIUS 0.005f
#define DIFFUSION 5e-6f
#define REPULSION 0.03f
#define BOT_RADIUS 0.045f
#define BOT_SPEED 0.12f
#define ROT_DIFF 0.4f
#define BIN_SIZE 0.01f
#define NBIN 202
#define NGRID (NBIN * NBIN)

/* --- Fast xoshiro256** PRNG + Box-Muller normal generator --- */

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t next_u64(uint64_t s[4]) {
    const uint64_t result = rotl64(s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

static inline float next_uniform(uint64_t s[4]) {
    /* (0, 1] open at 0 so logf is always finite */
    return (float)((next_u64(s) >> 40) + 1ULL) * (1.0f / 16777216.0f);
}

static inline void next_normal_pair(uint64_t s[4], float *z0, float *z1) {
    float u1 = next_uniform(s);
    float u2 = next_uniform(s);
    float r = sqrtf(-2.0f * logf(u1));
    float theta = 6.28318530717958647692f * u2;
    *z0 = r * cosf(theta);
    *z1 = r * sinf(theta);
}

/* --- Geometry (matches arena.py _sd_pie / sd_bot) --- */

static inline float sd_pie(float px, float py, float cx, float cy, float r) {
    float qx = fabsf(px);
    float l = hypotf(qx, py) - r;
    float dot = qx * cx + py * cy;
    float t = dot < 0.0f ? 0.0f : (dot > r ? r : dot);
    float m = hypotf(qx - cx * t, py - cy * t);
    float cross = cy * qx - cx * py;
    float sgn = cross > 0.0f ? 1.0f : (cross < 0.0f ? -1.0f : 0.0f);
    return l > m * sgn ? l : m * sgn;
}

static inline float sd_bot(float px, float py, float r, float m, float sm, float cm) {
    float disk = hypotf(px, py) - r;
    if (m <= 0.0f) return disk;
    float wedge = sd_pie(py, px, sm, cm, 2.0f * r);
    return disk > -wedge ? disk : -wedge;
}

static inline int clamp_bin(int v) {
    return v < 0 ? 0 : (v >= NBIN ? NBIN - 1 : v);
}

static inline int bin_of_xy(float x, float y) {
    int bx = clamp_bin((int)floorf((x + 1.0f) / BIN_SIZE) + 1);
    int by = clamp_bin((int)floorf((y + 1.0f) / BIN_SIZE) + 1);
    return by * NBIN + bx;
}

/* --- Crowding pressure spill (matches arena.py _spill) --- */

static void apply_spill(
    int n,
    float *px,
    float *py,
    const uint8_t *alive,
    int pack,
    int32_t *flat,
    int32_t *counts,
    float *excess,
    float *blur,
    float *tmp
) {
    memset(counts, 0, sizeof(int32_t) * NGRID);
    for (int i = 0; i < n; i++) {
        if (alive[i]) {
            int f = bin_of_xy(px[i], py[i]);
            flat[i] = f;
            counts[f]++;
        } else {
            flat[i] = NGRID;
        }
    }

    int any_crowded = 0;
    float fpack = (float)pack;
    for (int idx = 0; idx < NGRID; idx++) {
        float ex = (float)counts[idx] - fpack;
        if (ex > 0.0f) {
            excess[idx] = ex;
            blur[idx] = ex;
            any_crowded = 1;
        } else {
            excess[idx] = 0.0f;
            blur[idx] = 0.0f;
        }
    }
    if (!any_crowded) return;

    /* Three rounds of 5-tap circular box blur: axis 0 (y) then axis 1 (x) */
    for (int round = 0; round < 3; round++) {
        for (int y = 0; y < NBIN; y++) {
            int ym2 = (y + NBIN - 2) % NBIN;
            int ym1 = (y + NBIN - 1) % NBIN;
            int yp1 = (y + 1) % NBIN;
            int yp2 = (y + 2) % NBIN;
            const float *r0 = blur + ym2 * NBIN;
            const float *r1 = blur + ym1 * NBIN;
            const float *r2 = blur + y * NBIN;
            const float *r3 = blur + yp1 * NBIN;
            const float *r4 = blur + yp2 * NBIN;
            float *dst = tmp + y * NBIN;
            for (int x = 0; x < NBIN; x++) {
                dst[x] = (r0[x] + r1[x] + r2[x] + r3[x] + r4[x]) * 0.2f;
            }
        }
        for (int y = 0; y < NBIN; y++) {
            const float *src = tmp + y * NBIN;
            float *dst = blur + y * NBIN;
            /* Interior fast path */
            dst[0] = (src[NBIN - 2] + src[NBIN - 1] + src[0] + src[1] + src[2]) * 0.2f;
            dst[1] = (src[NBIN - 1] + src[0] + src[1] + src[2] + src[3]) * 0.2f;
            for (int x = 2; x < NBIN - 2; x++) {
                dst[x] = (src[x - 2] + src[x - 1] + src[x] + src[x + 1] + src[x + 2]) * 0.2f;
            }
            dst[NBIN - 2] = (src[NBIN - 4] + src[NBIN - 3] + src[NBIN - 2] + src[NBIN - 1] + src[0]) * 0.2f;
            dst[NBIN - 1] = (src[NBIN - 3] + src[NBIN - 2] + src[NBIN - 1] + src[0] + src[1]) * 0.2f;
        }
    }

    /* Move cells in over-packed bins half a bin down the gradient */
    float half_bin = 0.5f * BIN_SIZE;
    for (int i = 0; i < n; i++) {
        if (!alive[i]) continue;
        int f = flat[i];
        if (excess[f] <= 0.0f) continue;
        int y = f / NBIN;
        int x = f - y * NBIN;
        int xm1 = (x == 0) ? (NBIN - 1) : (x - 1);
        int xp1 = (x == NBIN - 1) ? 0 : (x + 1);
        int ym1 = (y == 0) ? (NBIN - 1) : (y - 1);
        int yp1 = (y == NBIN - 1) ? 0 : (y + 1);
        float gx = (blur[y * NBIN + xp1] - blur[y * NBIN + xm1]) * 0.5f;
        float gy = (blur[yp1 * NBIN + x] - blur[ym1 * NBIN + x]) * 0.5f;
        float norm = sqrtf(gx * gx + gy * gy);
        if (norm > 1e-9f) {
            float sc = -half_bin / norm;
            px[i] += gx * sc;
            py[i] += gy * sc;
        }
    }
}

/* --- Main multi-step advance kernel ---
 *
 * pos:        float32[2 * n], interleaved (x, y), updated in place
 * alive:      uint8[n]
 * touch_slot: int32[n], updated in place
 * touch_step: int32[n], updated in place
 * nact:       number of active bots
 * bx..bmouth: float32[nact] (bx, by, bheading updated in place)
 * bslot:      int32[nact]
 * rng_state:  uint64[4], updated in place (unused if bot_noise & cell_noise are non-NULL)
 * bot_noise:  optional float32[steps * nact] standard normals (NULL = use internal RNG)
 * cell_noise: optional float32[steps * n * 2] standard normals (NULL = use internal RNG)
 * Returns total neighbor-bin overflow count across all steps.
 */
int64_t arena_advance(
    int n,
    float *pos,
    const uint8_t *alive,
    int32_t *touch_slot,
    int32_t *touch_step,
    int nact,
    float *bx,
    float *by,
    float *bheading,
    const float *bturn,
    const float *bspeed,
    const float *bmouth,
    const int32_t *bslot,
    int32_t step0,
    float dt,
    float stick,
    int steps,
    int cap,
    int pack,
    uint64_t *rng_state,
    const float *bot_noise,
    const float *cell_noise
) {
    /* Workspace allocation */
    float *px = (float *)malloc(sizeof(float) * (size_t)n);
    float *py = (float *)malloc(sizeof(float) * (size_t)n);
    float *nx = (float *)malloc(sizeof(float) * (size_t)n);
    float *ny = (float *)malloc(sizeof(float) * (size_t)n);
    float *spx = (float *)malloc(sizeof(float) * (size_t)n);
    float *spy = (float *)malloc(sizeof(float) * (size_t)n);
    int32_t *flat = (int32_t *)malloc(sizeof(int32_t) * (size_t)n);
    int32_t *order = (int32_t *)malloc(sizeof(int32_t) * (size_t)n);
    int32_t *ts_step = (int32_t *)malloc(sizeof(int32_t) * (size_t)n);

    int32_t *starts = (int32_t *)malloc(sizeof(int32_t) * (size_t)(NGRID + 2));
    int32_t *cursor = (int32_t *)malloc(sizeof(int32_t) * (size_t)(NGRID + 1));

    float *excess = NULL;
    float *blur = NULL;
    float *tmp = NULL;
    if (pack > 0) {
        excess = (float *)malloc(sizeof(float) * NGRID);
        blur = (float *)malloc(sizeof(float) * NGRID);
        tmp = (float *)malloc(sizeof(float) * NGRID);
    }

    float *bpush_x = (float *)malloc(sizeof(float) * (size_t)(nact > 0 ? nact : 1));
    float *bpush_y = (float *)malloc(sizeof(float) * (size_t)(nact > 0 ? nact : 1));
    float *bsin_m = (float *)malloc(sizeof(float) * (size_t)(nact > 0 ? nact : 1));
    float *bcos_m = (float *)malloc(sizeof(float) * (size_t)(nact > 0 ? nact : 1));

    for (int i = 0; i < n; i++) {
        px[i] = pos[2 * i];
        py[i] = pos[2 * i + 1];
    }
    for (int k = 0; k < nact; k++) {
        bsin_m[k] = sinf(bmouth[k]);
        bcos_m[k] = cosf(bmouth[k]);
    }

    const float rot_sigma = sqrtf(2.0f * ROT_DIFF * dt);
    const float diff_sigma = sqrtf(2.0f * DIFFUSION * dt);
    const float r = CELL_RADIUS;
    const float two_r = 2.0f * r;
    const float two_r_sq = two_r * two_r;
    const float inv_r = 1.0f / r;
    const float inv_half_r = 1.0f / (0.5f * r);
    const float bot_lim = 1.0f - BOT_RADIUS;
    const float two_bot_r = 2.0f * BOT_RADIUS;
    const float hit_bound = BOT_RADIUS + r + 1e-4f;
    const float hit_bound_sq = hit_bound * hit_bound;

    int64_t total_over = 0;

    for (int s = 0; s < steps; s++) {
        /* 1. Move bots */
        if (nact > 0) {
            for (int k = 0; k < nact; k++) {
                float z;
                if (bot_noise != NULL) {
                    z = bot_noise[(size_t)s * (size_t)nact + (size_t)k];
                } else {
                    float z0, z1;
                    next_normal_pair(rng_state, &z0, &z1);
                    z = z0;
                }
                float h = bheading[k] + bturn[k] * dt + z * rot_sigma;
                bheading[k] = h;
                bx[k] += cosf(h) * BOT_SPEED * bspeed[k] * dt;
                by[k] += sinf(h) * BOT_SPEED * bspeed[k] * dt;
                bpush_x[k] = 0.0f;
                bpush_y[k] = 0.0f;
            }
            /* Simultaneous Jacobi pair repulsion */
            for (int i = 0; i < nact; i++) {
                float xi = bx[i], yi = by[i];
                for (int j = i + 1; j < nact; j++) {
                    float dx = bx[j] - xi;
                    float dy = by[j] - yi;
                    float d = hypotf(dx, dy);
                    if (d > 0.0f && d < two_bot_r) {
                        float push = (two_bot_r - d) * 0.5f / d;
                        float pdx = dx * push;
                        float pdy = dy * push;
                        bpush_x[i] += pdx;
                        bpush_y[i] += pdy;
                        bpush_x[j] -= pdx;
                        bpush_y[j] -= pdy;
                    }
                }
            }
            for (int k = 0; k < nact; k++) {
                float x = bx[k] - bpush_x[k];
                float y = by[k] - bpush_y[k];
                float rr = hypotf(x, y);
                if (rr > bot_lim) {
                    float nx_b = x / rr;
                    float ny_b = y / rr;
                    x = nx_b * bot_lim;
                    y = ny_b * bot_lim;
                    float h = bheading[k];
                    float ch = cosf(h), sh = sinf(h);
                    float along = ch * nx_b + sh * ny_b;
                    if (along > 0.0f) {
                        float hx = ch - 2.0f * along * nx_b;
                        float hy = sh - 2.0f * along * ny_b;
                        bheading[k] = atan2f(hy, hx);
                    }
                }
                bx[k] = x;
                by[k] = y;
            }
        }

        /* 2. Crowding spill (optional) */
        if (pack > 0) {
            apply_spill(n, px, py, alive, pack, flat, cursor, excess, blur, tmp);
        }

        /* 3. Bin live cells with O(N) stable counting sort */
        memset(cursor, 0, sizeof(int32_t) * (NGRID + 1));
        for (int i = 0; i < n; i++) {
            int f = alive[i] ? bin_of_xy(px[i], py[i]) : NGRID;
            flat[i] = f;
            cursor[f]++;
        }
        int32_t acc = 0;
        for (int b = 0; b <= NGRID; b++) {
            starts[b] = acc;
            acc += cursor[b];
            cursor[b] = starts[b];
        }
        starts[NGRID + 1] = acc;

        for (int i = 0; i < n; i++) {
            int pos_idx = cursor[flat[i]]++;
            order[pos_idx] = i;
            spx[pos_idx] = px[i];
            spy[pos_idx] = py[i];
        }

        /* 4. Cell-cell forces + Brownian diffusion */
        const float *cnoise_step = cell_noise ? (cell_noise + (size_t)s * (size_t)n * 2ULL) : NULL;
        for (int i = 0; i < n; i++) {
            if (!alive[i]) {
                nx[i] = px[i];
                ny[i] = py[i];
                ts_step[i] = 0;
                continue;
            }
            int f = flat[i];
            int cy = f / NBIN;
            int cx = f - cy * NBIN;
            float xi = px[i], yi = py[i];
            float fx = 0.0f, fy = 0.0f;

            for (int dy = -1; dy <= 1; dy++) {
                int nby = clamp_bin(cy + dy);
                int row_off = nby * NBIN;
                for (int dx = -1; dx <= 1; dx++) {
                    int nbx = clamp_bin(cx + dx);
                    int nb = row_off + nbx;
                    int32_t st = starts[nb];
                    int32_t en = starts[nb + 1];
                    int32_t cnt = en - st;
                    if (cap > 0 && cnt > cap) {
                        total_over += (int64_t)(cnt - cap);
                        en = st + cap;
                    }
                    for (int32_t idx = st; idx < en; idx++) {
                        int32_t j = order[idx];
                        if (j == i) continue;
                        float dxp = xi - spx[idx];
                        float dyp = yi - spy[idx];
                        float d2 = dxp * dxp + dyp * dyp;
                        if (d2 <= 0.0f || d2 >= two_r_sq) continue;
                        float dist = sqrtf(d2);
                        float force;
                        if (dist < r) {
                            force = (1.0f - dist * inv_r) * REPULSION;
                        } else {
                            force = -(1.0f - fabsf(dist - 1.5f * r) * inv_half_r) * stick;
                        }
                        float sf = force / dist;
                        fx += dxp * sf;
                        fy += dyp * sf;
                    }
                }
            }

            float zx, zy;
            if (cnoise_step != NULL) {
                zx = cnoise_step[2 * i];
                zy = cnoise_step[2 * i + 1];
            } else {
                next_normal_pair(rng_state, &zx, &zy);
            }
            nx[i] = xi + fx * dt + zx * diff_sigma;
            ny[i] = yi + fy * dt + zy * diff_sigma;
            ts_step[i] = 0;
        }

        /* 5. Sequential bot pushing (exact bounding-circle filter, matches JAX push_one) */
        for (int k = 0; k < nact; k++) {
            float xk = bx[k], yk = by[k];
            float hk = bheading[k];
            float ch = cosf(hk), sh = sinf(hk);
            float mk = bmouth[k], sm = bsin_m[k], cm = bcos_m[k];
            int32_t sk = bslot[k];

            for (int i = 0; i < n; i++) {
                if (!alive[i]) continue;
                float rx = nx[i] - xk;
                float ry = ny[i] - yk;
                if (rx * rx + ry * ry >= hit_bound_sq) continue;
                float lx = ch * rx + sh * ry;
                float ly = -sh * rx + ch * ry;
                float dist = sd_bot(lx, ly, BOT_RADIUS, mk, sm, cm);
                if (dist < r) {
                    const float e = 0.001f;
                    float gx = sd_bot(lx + e, ly, BOT_RADIUS, mk, sm, cm)
                             - sd_bot(lx - e, ly, BOT_RADIUS, mk, sm, cm);
                    float gy = sd_bot(lx, ly + e, BOT_RADIUS, mk, sm, cm)
                             - sd_bot(lx, ly - e, BOT_RADIUS, mk, sm, cm);
                    if (gx * gx + gy * gy < 1e-12f) {
                        gx = lx;
                        gy = ly;
                    }
                    float nrm = hypotf(gx, gy);
                    if (nrm <= 0.0f) nrm = 1.0f;
                    float nlx = gx / nrm;
                    float nly = gy / nrm;
                    float amt = r - dist;
                    nx[i] += (ch * nlx - sh * nly) * amt;
                    ny[i] += (sh * nlx + ch * nly) * amt;
                    ts_step[i] = sk;
                }
            }
        }

        /* 6. Dish edge reflection & touch updates */
        int32_t cur_step = step0 + s;
        for (int i = 0; i < n; i++) {
            if (!alive[i]) continue;
            float xi = nx[i], yi = ny[i];
            float rr = hypotf(xi, yi);
            if (rr > 1.0f) {
                float sc = fmaxf(2.0f - rr, 0.0f) / rr;
                xi *= sc;
                yi *= sc;
            }
            px[i] = xi;
            py[i] = yi;
            if (ts_step[i] > 0) {
                touch_slot[i] = ts_step[i];
                touch_step[i] = cur_step;
            }
        }
    }

    for (int i = 0; i < n; i++) {
        pos[2 * i] = px[i];
        pos[2 * i + 1] = py[i];
    }

    free(px);
    free(py);
    free(nx);
    free(ny);
    free(spx);
    free(spy);
    free(flat);
    free(order);
    free(ts_step);
    free(starts);
    free(cursor);
    free(excess);
    free(blur);
    free(tmp);
    free(bpush_x);
    free(bpush_y);
    free(bsin_m);
    free(bcos_m);

    return total_over;
}
