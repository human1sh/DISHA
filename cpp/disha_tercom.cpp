#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace py = pybind11;

namespace {

// Fast deterministic xorshift64* PRNG with cached Box-Muller Gaussian pairs
struct FastRng {
    uint64_t state;
    bool has_spare = false;
    double spare = 0.0;

    explicit FastRng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline double normal01() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = uniform01();
        if (u1 < 1e-12) u1 = 1e-12;
        const double u2 = uniform01();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 6.28318530717958647692 * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta);
    }
};

inline double sample_dem_bilinear(
    const double* __restrict dem, int nrows, int ncols,
    double e, double n, double e_min, double n_max,
    double inv_dx, double inv_dy, bool& in_bounds
) {
    const double col = (e - e_min) * inv_dx;
    const double row = (n_max - n) * inv_dy;
    const int max_c = ncols - 1;
    const int max_r = nrows - 1;
    if (col < 0.0 || col > static_cast<double>(max_c) ||
        row < 0.0 || row > static_cast<double>(max_r)) {
        in_bounds = false;
        return 0.0;
    }
    in_bounds = true;
    int c0 = static_cast<int>(col);
    int r0 = static_cast<int>(row);
    if (c0 >= max_c) c0 = max_c - 1;
    if (r0 >= max_r) r0 = max_r - 1;
    const double fc = col - static_cast<double>(c0);
    const double fr = row - static_cast<double>(r0);

    const double* row0 = dem + r0 * ncols + c0;
    const double* row1 = row0 + ncols;
    const double top = row0[0] + (row0[1] - row0[0]) * fc;
    const double bot = row1[0] + (row1[1] - row1[0]) * fc;
    return top + (bot - top) * fr;
}

inline void systematic_resample(
    const std::vector<double>& weights,
    std::vector<int>& indices,
    double u0
) {
    const int n = static_cast<int>(weights.size());
    const double step = 1.0 / static_cast<double>(n);
    double cdf = weights[0];
    int i = 0;
    for (int j = 0; j < n; ++j) {
        const double u = u0 + static_cast<double>(j) * step;
        while (u > cdf && i < n - 1) {
            ++i;
            cdf += weights[i];
        }
        indices[j] = i;
    }
}

py::dict run_tercom(
    py::array_t<double, py::array::c_style | py::array::forcecast> dem_arr,
    double e_min,
    double n_max,
    double dx,
    double dy,
    py::array_t<double, py::array::c_style | py::array::forcecast> init_e_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> init_n_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> d_east_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> d_north_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> h_agl_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> z_baro_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> active_mask_arr,
    double proc_std,
    double sigma_h,
    double resample_ess_frac,
    uint64_t seed
) {
    const auto dem_info = dem_arr.request();
    if (dem_info.ndim != 2) {
        throw std::runtime_error("dem must be 2D");
    }
    const int nrows = static_cast<int>(dem_info.shape[0]);
    const int ncols = static_cast<int>(dem_info.shape[1]);
    const double* __restrict dem = static_cast<const double*>(dem_info.ptr);

    const int n_particles = static_cast<int>(init_e_arr.size());
    const int n_steps = static_cast<int>(d_east_arr.size());
    const double inv_n = 1.0 / static_cast<double>(n_particles);
    const double lw0 = std::log(inv_n);
    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;

    std::vector<double> pe(init_e_arr.data(), init_e_arr.data() + n_particles);
    std::vector<double> pn(init_n_arr.data(), init_n_arr.data() + n_particles);
    std::vector<double> pe_tmp(n_particles), pn_tmp(n_particles);
    std::vector<double> w(n_particles, inv_n);
    std::vector<double> cur_lw(n_particles, lw0);
    std::vector<double> log_w(n_particles, lw0);
    std::vector<double> radii(n_particles, 0.0);
    std::vector<int> idx(n_particles, 0);

    // Fixed-bin O(N) weighted radial quantile histogram (64 bins)
    constexpr int NBINS = 64;
    double hist_w[NBINS];

    const double* d_east = d_east_arr.data();
    const double* d_north = d_north_arr.data();
    const double* h_agl = h_agl_arr.data();
    const double* z_baro = z_baro_arr.data();
    const double* active = active_mask_arr.data();

    py::array_t<double> est_e(n_steps);
    py::array_t<double> est_n(n_steps);
    py::array_t<double> std_e(n_steps);
    py::array_t<double> std_n(n_steps);
    py::array_t<double> p50_r(n_steps);
    py::array_t<double> p90_r(n_steps);
    py::array_t<double> ess_out(n_steps);

    double* est_e_p = est_e.mutable_data();
    double* est_n_p = est_n.mutable_data();
    double* std_e_p = std_e.mutable_data();
    double* std_n_p = std_n.mutable_data();
    double* p50_p = p50_r.mutable_data();
    double* p90_p = p90_r.mutable_data();
    double* ess_p = ess_out.mutable_data();

    FastRng rng(seed);
    const double inv_2sig2 = -0.5 / (sigma_h * sigma_h);
    const double ess_thresh = resample_ess_frac * static_cast<double>(n_particles);

    for (int t = 0; t < n_steps; ++t) {
        const double de = d_east[t];
        const double dn = d_north[t];
        const bool do_update = (active[t] > 0.5) && std::isfinite(h_agl[t]) && std::isfinite(z_baro[t]);

        double max_lw = -1e300;
        if (do_update) {
            const double target_h = z_baro[t] - h_agl[t];
            for (int i = 0; i < n_particles; ++i) {
                const double e_i = pe[i] + de + proc_std * rng.normal01();
                const double n_i = pn[i] + dn + proc_std * rng.normal01();
                pe[i] = e_i;
                pn[i] = n_i;
                bool in_b = false;
                const double z_dem = sample_dem_bilinear(dem, nrows, ncols, e_i, n_i, e_min, n_max, inv_dx, inv_dy, in_b);
                double lw_i;
                if (!in_b || !std::isfinite(z_dem)) {
                    lw_i = cur_lw[i] - 25.0;
                } else {
                    const double err = z_dem - target_h;
                    lw_i = cur_lw[i] + err * err * inv_2sig2;
                }
                log_w[i] = lw_i;
                if (lw_i > max_lw) max_lw = lw_i;
            }

            double wsum = 0.0;
            for (int i = 0; i < n_particles; ++i) {
                const double wi = std::exp(log_w[i] - max_lw);
                w[i] = wi;
                wsum += wi;
            }
            if (wsum > 0.0) {
                const double inv_s = 1.0 / wsum;
                const double log_z = std::log(wsum) + max_lw;
                for (int i = 0; i < n_particles; ++i) {
                    w[i] *= inv_s;
                    cur_lw[i] = log_w[i] - log_z;
                }
            } else {
                std::fill(w.begin(), w.end(), inv_n);
                std::fill(cur_lw.begin(), cur_lw.end(), lw0);
            }
        } else {
            for (int i = 0; i < n_particles; ++i) {
                pe[i] += de + proc_std * rng.normal01();
                pn[i] += dn + proc_std * rng.normal01();
            }
        }

        double me = 0.0, mn = 0.0, w2 = 0.0;
        for (int i = 0; i < n_particles; ++i) {
            const double wi = w[i];
            me += wi * pe[i];
            mn += wi * pn[i];
            w2 += wi * wi;
        }
        double ve = 0.0, vn = 0.0, rmax = 0.0;
        for (int i = 0; i < n_particles; ++i) {
            const double re = pe[i] - me;
            const double rn = pn[i] - mn;
            const double wi = w[i];
            const double r2 = re * re + rn * rn;
            ve += wi * re * re;
            vn += wi * rn * rn;
            const double r = std::sqrt(r2);
            radii[i] = r;
            if (r > rmax) rmax = r;
        }
        const double ess = (w2 > 0.0) ? (1.0 / w2) : 0.0;

        // O(N) weighted quantile via 64-bin CDF histogram (max bin error < rmax/64)
        double r50 = rmax, r90 = rmax;
        if (rmax > 1e-9) {
            std::fill(hist_w, hist_w + NBINS, 0.0);
            const double scale = static_cast<double>(NBINS - 1) / rmax;
            for (int i = 0; i < n_particles; ++i) {
                int b = static_cast<int>(radii[i] * scale);
                if (b >= NBINS) b = NBINS - 1;
                hist_w[b] += w[i];
            }
            double cw = 0.0;
            bool got50 = false;
            const double bin_w = rmax / static_cast<double>(NBINS - 1);
            for (int b = 0; b < NBINS; ++b) {
                cw += hist_w[b];
                if (!got50 && cw >= 0.50) { r50 = (static_cast<double>(b) + 0.5) * bin_w; got50 = true; }
                if (cw >= 0.90) { r90 = (static_cast<double>(b) + 0.5) * bin_w; break; }
            }
        }

        est_e_p[t] = me;
        est_n_p[t] = mn;
        std_e_p[t] = std::sqrt(std::max(ve, 0.0));
        std_n_p[t] = std::sqrt(std::max(vn, 0.0));
        p50_p[t] = r50;
        p90_p[t] = r90;
        ess_p[t] = ess;

        if (do_update && ess < ess_thresh) {
            const double u0 = rng.uniform01() * inv_n;
            systematic_resample(w, idx, u0);
            for (int i = 0; i < n_particles; ++i) {
                pe_tmp[i] = pe[idx[i]];
                pn_tmp[i] = pn[idx[i]];
                w[i] = inv_n;
                cur_lw[i] = lw0;
            }
            pe.swap(pe_tmp);
            pn.swap(pn_tmp);
        }
    }

    py::dict out;
    out["est_e"] = est_e;
    out["est_n"] = est_n;
    out["std_e"] = std_e;
    out["std_n"] = std_n;
    out["p50_r"] = p50_r;
    out["p90_r"] = p90_r;
    out["ess"] = ess_out;
    return out;
}

py::array_t<double> likelihood_step(
    py::array_t<double, py::array::c_style | py::array::forcecast> dem_arr,
    double e_min,
    double n_max,
    double dx,
    double dy,
    py::array_t<double, py::array::c_style | py::array::forcecast> pe_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> pn_arr,
    double h_agl_obs,
    double z_baro,
    double sigma_h
) {
    const auto dem_info = dem_arr.request();
    const int nrows = static_cast<int>(dem_info.shape[0]);
    const int ncols = static_cast<int>(dem_info.shape[1]);
    const double* __restrict dem = static_cast<const double*>(dem_info.ptr);
    const int n = static_cast<int>(pe_arr.size());
    const double* pe = pe_arr.data();
    const double* pn = pn_arr.data();
    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;

    py::array_t<double> weights(n);
    double* w = weights.mutable_data();
    std::vector<double> lw(n);
    const double inv_2sig2 = -0.5 / (sigma_h * sigma_h);
    double max_lw = -1e300;
    for (int i = 0; i < n; ++i) {
        bool in_b = false;
        const double z_dem = sample_dem_bilinear(dem, nrows, ncols, pe[i], pn[i], e_min, n_max, inv_dx, inv_dy, in_b);
        if (!in_b || !std::isfinite(z_dem)) {
            lw[i] = -25.0;
        } else {
            const double err = h_agl_obs - (z_baro - z_dem);
            lw[i] = err * err * inv_2sig2;
        }
        if (lw[i] > max_lw) max_lw = lw[i];
    }
    double wsum = 0.0;
    for (int i = 0; i < n; ++i) {
        w[i] = std::exp(lw[i] - max_lw);
        wsum += w[i];
    }
    const double inv = (wsum > 0.0) ? (1.0 / wsum) : (1.0 / static_cast<double>(n));
    for (int i = 0; i < n; ++i) w[i] *= inv;
    return weights;
}

}  // namespace

PYBIND11_MODULE(disha_tercom, m) {
    m.doc() = "DISHA C++17 TERCOM particle filter kernel (xorshift64* + Box-Muller + O(N) quantile)";
    m.def("run_tercom", &run_tercom,
          py::arg("dem"), py::arg("e_min"), py::arg("n_max"), py::arg("dx"), py::arg("dy"),
          py::arg("init_e"), py::arg("init_n"),
          py::arg("d_east"), py::arg("d_north"),
          py::arg("h_agl"), py::arg("z_baro"), py::arg("active_mask"),
          py::arg("proc_std"), py::arg("sigma_h"),
          py::arg("resample_ess_frac") = 0.5,
          py::arg("seed") = 42);
    m.def("likelihood_step", &likelihood_step,
          py::arg("dem"), py::arg("e_min"), py::arg("n_max"), py::arg("dx"), py::arg("dy"),
          py::arg("pe"), py::arg("pn"),
          py::arg("h_agl_obs"), py::arg("z_baro"), py::arg("sigma_h"));
}
