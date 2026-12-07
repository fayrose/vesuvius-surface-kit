// License: MIT
// True Full-3D O(E) Radix-Bucketed Mutex Watershed over (Z, H, W) 18-ch Affinity + 3D Center-Offset Volumes.
// Treats the ENTIRE scroll as ONE connected 3D graph (in-plane + vertical Z attractive edges
// vs full-3D XY/Z/diagonal repulsive mutex barriers + optional 3D sheet-center offset divergence):
// sheets flow around 2D tears in 3D while cleanly separating touching wraps in any 3D orientation!
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define VSK_EXPORT __declspec(dllexport)
#else
#define VSK_EXPORT
#endif

struct Edge {
    int32_t u;
    int32_t v;
};

static inline int32_t uf_find(std::vector<int32_t>& parent, int32_t a) {
    while (parent[a] != a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    return a;
}

extern "C" VSK_EXPORT int mutex_watershed_3d_full(
    int Z, int H, int W,
    const uint8_t* band,
    const uint8_t* aff_x1,   // dx=+1 attractive
    const uint8_t* aff_y1,   // dy=+1 attractive
    const uint8_t* aff_z1,   // dz=+1 attractive
    const uint8_t* aff_x2,   // dx=+2 repulsive
    const uint8_t* aff_y2,   // dy=+2 repulsive
    const uint8_t* aff_x4,   // dx=+4 repulsive
    const uint8_t* aff_y4,   // dy=+4 repulsive
    const uint8_t* aff_d1,   // dy=+3,dx=+3 repulsive
    const uint8_t* aff_d2,   // dy=+3,dx=-3 repulsive
    const uint8_t* const* extra_rep_ptrs, // optional additional 3D/long-range repulsive affinity channels
    const int* extra_dz,
    const int* extra_dy,
    const int* extra_dx,
    int n_extra_rep,
    const float* off_z,      // optional 3D sheet-center offset (oz, oy, ox) in voxels
    const float* off_y,
    const float* off_x,
    float off_div_thr,       // <= 0 disables offset divergence barrier; > 0 blocks/repels diverging 1-hop pairs
    int band_thr,
    int attr_thr,
    int rep_thr,
    int min_voxels,
    int rep_boost,
    int32_t* out_labels
) {
    if (Z <= 0 || H <= 0 || W <= 0 || !band || !out_labels ||
        !aff_x1 || !aff_y1 || !aff_z1 || !aff_x2 || !aff_y2 ||
        !aff_x4 || !aff_y4 || !aff_d1 || !aff_d2) {
        return 0;
    }
    try {
    const int64_t HW = (int64_t)H * (int64_t)W;
    const int64_t N = (int64_t)Z * HW;
    const int64_t W64 = (int64_t)W;

    // 1. Assign dense node IDs [0..N_act-1] ONLY to active papyrus voxels (band >= band_thr)
    std::vector<int32_t> vid(N, -1);
    int32_t n_act = 0;
    for (int64_t i = 0; i < N; ++i) {
        if (band[i] >= band_thr) {
            vid[i] = n_act++;
        }
    }
    const bool verbose = (std::getenv("MUTEX3D_VERBOSE") != nullptr);
    if (verbose) {
        std::printf("[C++ 3D-MUTEX] Grid (%d,%d,%d) -> active papyrus voxels=%d (%.1f%%)\n",
                    Z, H, W, n_act, 100.0 * n_act / (double)N);
        std::fflush(stdout);
    }
    if (n_act == 0) {
        std::fill(out_labels, out_labels + N, 0);
        return 0;
    }

    // 2. Bucket edges by quantized priority [0..511]:
    //    even bucket = attractive (2*w), odd bucket = repulsive (2*w + 1, wins ties cleanly!)
    std::vector<std::vector<Edge>> buckets(512);
    int64_t n_attr = 0, n_rep = 0;

    const bool use_off = (off_z != nullptr && off_y != nullptr && off_x != nullptr && off_div_thr > 0.0f);
    const float off_div_thr_sq = use_off ? (off_div_thr * off_div_thr) : 0.0f;
    const int rboost = std::max(-255, std::min(255, rep_boost));

    auto push_attr = [&](int64_t idx1, int64_t idx2, uint8_t a, float dz, float dy, float dx) {
        int32_t u = vid[idx1], v = vid[idx2];
        if (u < 0 || v < 0) return;
        if (use_off) {
            // Distance between predicted 3D sheet centers for adjacent voxels u and v:
            // Same sheet -> centers coincide (d_c ~ 0..1 vx); touching distinct sheets -> centers diverge (d_c ~ 4..10 vx)!
            const float dcz = (dz + off_z[idx2]) - off_z[idx1];
            const float dcy = (dy + off_y[idx2]) - off_y[idx1];
            const float dcx = (dx + off_x[idx2]) - off_x[idx1];
            const float dc2 = dcz * dcz + dcy * dcy + dcx * dcx;
            if (dc2 >= off_div_thr_sq) {
                const float dc = std::sqrt(dc2);
                const float excess = std::min(1.0f, (dc - off_div_thr) / std::max(off_div_thr, 1.0f));
                const int rw = std::max(0, std::min(255, 180 + (int)(75.0f * excess) + rboost));
                buckets[2 * rw + 1].push_back({u, v});
                n_rep++;
                return; // Do not also add attractive bridge across diverging sheet centers!
            }
        }
        if (a >= attr_thr) {
            buckets[2 * (int)a].push_back({u, v});
            n_attr++;
        } else if (a <= 38) {
            // Very low short-range affinity (<0.15) acts as repulsive barrier using the same rep_boost
            int rw = std::max(0, std::min(255, (int)(255 - a) + rboost));
            buckets[2 * rw + 1].push_back({u, v});
            n_rep++;
        }
    };

    auto push_rep = [&](int64_t idx1, int64_t idx2, uint8_t a) {
        int32_t u = vid[idx1], v = vid[idx2];
        if (u >= 0 && v >= 0 && a < rep_thr) {
            // Injected rep_boost (clamped to [-255, 255]; Python LayerSeparatorConfig defaults to -2): positive favors cleaner separation
            int rw = std::max(0, std::min(255, (int)(255 - a) + rboost));
            buckets[2 * rw + 1].push_back({u, v});
            n_rep++;
        }
    };

    const bool has_extra = (n_extra_rep > 0 && extra_rep_ptrs != nullptr &&
                            extra_dz != nullptr && extra_dy != nullptr && extra_dx != nullptr);

    for (int z = 0; z < Z; ++z) {
        const int64_t zoff = (int64_t)z * HW;
        for (int y = 0; y < H; ++y) {
            const int64_t row = zoff + (int64_t)y * W64;
            for (int x = 0; x < W; ++x) {
                const int64_t idx = row + x;
                if (vid[idx] < 0) continue;
                // 3D Attractive 1-hop edges (in-plane + vertical Z!)
                if (x + 1 < W) push_attr(idx, idx + 1, aff_x1[idx], 0.0f, 0.0f, 1.0f);
                if (y + 1 < H) push_attr(idx, idx + W64, aff_y1[idx], 0.0f, 1.0f, 0.0f);
                if (z + 1 < Z) push_attr(idx, idx + HW, aff_z1[idx], 1.0f, 0.0f, 0.0f);
                // Core XY long-range repulsive mutex barriers
                if (x + 2 < W) push_rep(idx, idx + 2, aff_x2[idx]);
                if (y + 2 < H) push_rep(idx, idx + 2 * W64, aff_y2[idx]);
                if (x + 4 < W) push_rep(idx, idx + 4, aff_x4[idx]);
                if (y + 4 < H) push_rep(idx, idx + 4 * W64, aff_y4[idx]);
                if (y + 3 < H && x + 3 < W) push_rep(idx, idx + 3 * W64 + 3, aff_d1[idx]);
                if (y + 3 < H && x - 3 >= 0) push_rep(idx, idx + 3 * W64 - 3, aff_d2[idx]);
                // Optional 3D Z-axis & long-range repulsive mutex barriers (e.g. dz=2,4,8; dx/dy=8; diag)
                if (has_extra) {
                    for (int e = 0; e < n_extra_rep; ++e) {
                        const uint8_t* ptr = extra_rep_ptrs[e];
                        if (!ptr) continue;
                        const int nz = z + extra_dz[e];
                        const int ny = y + extra_dy[e];
                        const int nx = x + extra_dx[e];
                        if (nz >= 0 && nz < Z && ny >= 0 && ny < H && nx >= 0 && nx < W) {
                            const int64_t idx2 = (int64_t)nz * HW + (int64_t)ny * W64 + nx;
                            push_rep(idx, idx2, ptr[idx]);
                        }
                    }
                }
            }
        }
    }
    if (verbose) {
        std::printf("[C++ 3D-MUTEX] Collected %lld attractive + %lld repulsive edges (extra=%d, off=%d)...\n",
                    (long long)n_attr, (long long)n_rep, has_extra ? n_extra_rep : 0, use_off ? 1 : 0);
        std::fflush(stdout);
    }

    // 3. Linear-time O(E) Mutex Watershed Union-Find (small-to-large mutex set merge, exception-safe RAII!)
    std::vector<int32_t> parent(n_act);
    std::vector<int32_t> comp_sz(n_act, 1);
    for (int32_t i = 0; i < n_act; ++i) parent[i] = i;
    std::vector<std::unique_ptr<std::unordered_set<int32_t>>> mutex(n_act);

    auto get_set = [&](int32_t r) -> std::unordered_set<int32_t>* {
        if (!mutex[r]) mutex[r] = std::make_unique<std::unordered_set<int32_t>>();
        return mutex[r].get();
    };

    for (int b = 511; b >= 0; --b) {
        const bool is_rep = (b & 1) != 0;
        auto& vec = buckets[b];
        if (vec.empty()) continue;
        for (const auto& e : vec) {
            int32_t ru = uf_find(parent, e.u);
            int32_t rv = uf_find(parent, e.v);
            if (ru == rv) continue;
            if (is_rep) {
                get_set(ru)->insert(rv);
                get_set(rv)->insert(ru);
            } else {
                // Check mutex conflict strictly on smaller set first
                bool blocked = false;
                if (mutex[ru] && mutex[rv]) {
                    if (mutex[ru]->size() <= mutex[rv]->size()) {
                        blocked = (mutex[ru]->find(rv) != mutex[ru]->end());
                    } else {
                        blocked = (mutex[rv]->find(ru) != mutex[rv]->end());
                    }
                }
                if (blocked) continue;
                // Union small-to-large (merge smaller mutex set into larger!)
                int32_t sz_u = mutex[ru] ? (int32_t)mutex[ru]->size() : 0;
                int32_t sz_v = mutex[rv] ? (int32_t)mutex[rv]->size() : 0;
                if (sz_u < sz_v) std::swap(ru, rv);
                parent[rv] = ru;
                comp_sz[ru] += comp_sz[rv];
                if (mutex[rv]) {
                    auto* su = get_set(ru);
                    for (int32_t m : *mutex[rv]) {
                        int32_t rm = uf_find(parent, m);
                        if (rm == ru) continue;
                        su->insert(rm);
                        if (mutex[rm]) {
                            mutex[rm]->erase(rv);
                            mutex[rm]->insert(ru);
                        }
                    }
                    mutex[rv].reset();
                }
            }
        }
        // Release bucket memory immediately after processing!
        std::vector<Edge>().swap(vec);
    }

    // 4. Rank surviving 3D connected manifolds by total 3D voxel area descending!
    std::vector<std::pair<int32_t, int32_t>> roots;
    for (int32_t i = 0; i < n_act; ++i) {
        if (parent[i] == i && comp_sz[i] >= min_voxels) {
            roots.push_back({comp_sz[i], i});
        }
    }
    std::sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });

    std::vector<int32_t> root_to_id(n_act, 0);
    for (int32_t k = 0; k < (int32_t)roots.size(); ++k) {
        root_to_id[roots[k].second] = k + 1;
    }

    for (int64_t i = 0; i < N; ++i) {
        int32_t u = vid[i];
        if (u >= 0) {
            out_labels[i] = root_to_id[uf_find(parent, u)];
        } else {
            out_labels[i] = 0;
        }
    }
    if (verbose) {
        std::printf("[C++ 3D-MUTEX] DONE! Found %zu persistent 3D manifolds (>= %d voxels); top3 sizes=[%d, %d, %d]\n",
                    roots.size(), min_voxels,
                    roots.size() > 0 ? roots[0].first : 0,
                    roots.size() > 1 ? roots[1].first : 0,
                    roots.size() > 2 ? roots[2].first : 0);
        std::fflush(stdout);
    }
    return (int)roots.size();
    } catch (const std::bad_alloc&) {
        return -1;
    } catch (...) {
        return -2;
    }
}

// Backwards-compatible extended C ABI (XY repulsion + injectable rep_boost).
extern "C" VSK_EXPORT int mutex_watershed_3d_ex(
    int Z, int H, int W,
    const uint8_t* band,
    const uint8_t* aff_x1,
    const uint8_t* aff_y1,
    const uint8_t* aff_z1,
    const uint8_t* aff_x2,
    const uint8_t* aff_y2,
    const uint8_t* aff_x4,
    const uint8_t* aff_y4,
    const uint8_t* aff_d1,
    const uint8_t* aff_d2,
    int band_thr,
    int attr_thr,
    int rep_thr,
    int min_voxels,
    int rep_boost,
    int32_t* out_labels
) {
    return mutex_watershed_3d_full(
        Z, H, W, band,
        aff_x1, aff_y1, aff_z1,
        aff_x2, aff_y2, aff_x4, aff_y4, aff_d1, aff_d2,
        nullptr, nullptr, nullptr, nullptr, 0,
        nullptr, nullptr, nullptr, 0.0f,
        band_thr, attr_thr, rep_thr, min_voxels, rep_boost, out_labels
    );
}

// Backwards-compatible legacy C ABI entry point passing rep_boost = +8 (Python LayerSeparatorConfig defaults to -2).
extern "C" VSK_EXPORT int mutex_watershed_3d(
    int Z, int H, int W,
    const uint8_t* band,
    const uint8_t* aff_x1,
    const uint8_t* aff_y1,
    const uint8_t* aff_z1,
    const uint8_t* aff_x2,
    const uint8_t* aff_y2,
    const uint8_t* aff_x4,
    const uint8_t* aff_y4,
    const uint8_t* aff_d1,
    const uint8_t* aff_d2,
    int band_thr,
    int attr_thr,
    int rep_thr,
    int min_voxels,
    int32_t* out_labels
) {
    return mutex_watershed_3d_ex(
        Z, H, W, band,
        aff_x1, aff_y1, aff_z1,
        aff_x2, aff_y2, aff_x4, aff_y4, aff_d1, aff_d2,
        band_thr, attr_thr, rep_thr, min_voxels, 8, out_labels
    );
}
