#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace py = pybind11;

namespace {

inline double sample_dem_bilinear(
    const double* dem, int nrows, int ncols,
    double e, double n, double e_min, double n_max,
    double dx, double dy, bool& in_bounds
) {
    const double col = (e - e_min) / dx;
    const double row = (n_max - n) / dy;
    if (col < 0.0 || col > static_cast<double>(ncols - 1) ||
        row < 0.0 || row > static_cast<double>(nrows - 1)) {
        in_bounds = false;
        return 0.0;
    }
    in_bounds = true;
    int c0 = static_cast<int>(std::floor(col));
    int r0 = static_cast<int>(std::floor(row));
    if (c0 >= ncols - 1) c0 = ncols - 2;
    if (r0 >= nrows - 1) r0 = nrows - 2;
    const double fc = col - static_cast<double>(c0);
    const double fr = row - static_cast<double>(r0);

    const double v00 = dem[r0 * ncols + c0];
    const double v01 = dem[r0 * ncols + (c0 + 1)];
    const double v10 = dem[(r0 + 1) * ncols + c0];
    const double v11 = dem[(r0 + 1) * ncols + (c0 + 1)];

    const double top = v00 * (1.0 - fc) + v01 * fc;
    const double bot = v10 * (1.0 - fc) + v11 * fc;
    return top * (1.0 - fr) + bot * fr;
}

inline void systematic_resample(
    const std::vector<double>& weights,
    std::vector<int>& indices,
    double u0
) {
    const int n = static_cast<int>(weights.size());
    indices.resize(n);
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
    const double* dem = static_cast<const double*>(dem_info.ptr);

    const int n_particles = static_cast<int>(init_e_arr.size());
    const int n_steps = static_cast<int>(d_east_arr.size());

    std::vector<double> pe(init_e_arr.data(), init_e_arr.data() + n_particles);
    std::vector<double> pn(init_n_arr.data(), init_n_arr.data() + n_particles);
    std::vector<double> pe_tmp(n_particles), pn_tmp(n_particles);
    std::vector<double> w(n_particles, 1.0 / static_cast<double>(n_particles));
    std::vector<double> log_w(n_particles, 0.0);
    std::vector<double> radii(n_particles, 0.0);
    std::vector<int> idx(n_particles, 0);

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

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    const double inv_2sig2 = -0.5 / (sigma_h * sigma_h);
    const double ess_thresh = resample_ess_frac * static_cast<double>(n_particles);

    // Also update particle log-weights directly to avoid O(N) std::log per step.
    std::vector<double> cur_lw(n_particles, -std::log(static_cast<double>(n_particles)));
    for (int t = 0; t < n_steps; ++t) {
        const double de = d_east[t];
        const double dn = d_north[t];
        const bool do_update = (active[t] > 0.5) && std::isfinite(h_agl[t]) && std::isfinite(z_baro[t]);

        double max_lw = -1e300;
        for (int i = 0; i < n_particles; ++i) {
            pe[i] += de + proc_std * norm(rng);
            pn[i] += dn + proc_std * norm(rng);
            if (do_update) {
                bool in_b = false;
                const double z_dem = sample_dem_bilinear(dem, nrows, ncols, pe[i], pn[i], e_min, n_max, dx, dy, in_b);
                if (!in_b || !std::isfinite(z_dem)) {
                    log_w[i] = cur_lw[i] - 25.0;
                } else {
                    const double pred_agl = z_baro[t] - z_dem;
                    const double err = h_agl[t] - pred_agl;
                    log_w[i] = cur_lw[i] + err * err * inv_2sig2;
                }
                if (log_w[i] > max_lw) max_lw = log_w[i];
            }
        }

        if (do_update) {
            double wsum = 0.0;
            for (int i = 0; i < n_particles; ++i) {
                w[i] = std::exp(log_w[i] - max_lw);
                wsum += w[i];
            }
            if (wsum > 0.0) {
                const double inv = 1.0 / wsum;
                const double log_z = std::log(wsum) + max_lw;
                for (int i = 0; i < n_particles; ++i) {
                    w[i] *= inv;
                    cur_lw[i] = log_w[i] - log_z;
                }
            } else {
                const double inv = 1.0 / static_cast<double>(n_particles);
                const double lw0 = std::log(inv);
                for (int i = 0; i < n_particles; ++i) {
                    w[i] = inv;
                    cur_lw[i] = lw0;
                }
            }
        }

        double me = 0.0, mn = 0.0, w2 = 0.0;
        for (int i = 0; i < n_particles; ++i) {
            me += w[i] * pe[i];
            mn += w[i] * pn[i];
            w2 += w[i] * w[i];
        }
        double ve = 0.0, vn = 0.0;
        for (int i = 0; i < n_particles; ++i) {
            const double re = pe[i] - me;
            const double rn = pn[i] - mn;
            ve += w[i] * re * re;
            vn += w[i] * rn * rn;
            radii[i] = std::sqrt(re * re + rn * rn);
        }
        const double ess = (w2 > 0.0) ? (1.0 / w2) : 0.0;

        // Weighted radial quantiles: fast O(N) nth_element when near-uniform,
        // otherwise partial-sorted index scan.
        double r50 = 0.0, r90 = 0.0;
        if (ess > 0.70 * static_cast<double>(n_particles)) {
            const int k50 = std::min(n_particles - 1, n_particles / 2);
            const int k90 = std::min(n_particles - 1, static_cast<int>(0.90 * n_particles));
            std::nth_element(radii.begin(), radii.begin() + k90, radii.end());
            r90 = radii[k90];
            std::nth_element(radii.begin(), radii.begin() + k50, radii.begin() + k90);
            r50 = radii[k50];
        } else {
            // Fast 2-pass exact weighted quantile via nth_element would be complex;
            // sort indices only when ESS drops significantly.
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return radii[a] < radii[b]; });
            double cw = 0.0;
            bool got50 = false;
            r50 = radii[idx.back()];
            r90 = radii[idx.back()];
            for (int k = 0; k < n_particles; ++k) {
                const int j = idx[k];
                cw += w[j];
                if (!got50 && cw >= 0.50) { r50 = radii[j]; got50 = true; }
                if (cw >= 0.90) { r90 = radii[j]; break; }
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
            const double u0 = unif(rng) / static_cast<double>(n_particles);
            systematic_resample(w, idx, u0);
            const double inv_n = 1.0 / static_cast<double>(n_particles);
            const double lw0 = std::log(inv_n);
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

// Deterministic single-step likelihood update helper for exact parity unit tests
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
    const double* dem = static_cast<const double*>(dem_info.ptr);
    const int n = static_cast<int>(pe_arr.size());
    const double* pe = pe_arr.data();
    const double* pn = pn_arr.data();

    py::array_t<double> weights(n);
    double* w = weights.mutable_data();
    std::vector<double> lw(n);
    const double inv_2sig2 = -0.5 / (sigma_h * sigma_h);
    double max_lw = -1e300;
    for (int i = 0; i < n; ++i) {
        bool in_b = false;
        const double z_dem = sample_dem_bilinear(dem, nrows, ncols, pe[i], pn[i], e_min, n_max, dx, dy, in_b);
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
    m.doc() = "DISHA C++17 TERCOM particle filter kernel";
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
