// src/models/qwen4exp/serve/prompt_windows.cpp - request prompt_windows operations.
#include <vector>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace basalt::models::qwen4exp::serve {

// A short part of the prompt - the new message of a chat that continues from a checkpoint, the assistant
// header - goes through the verify windows, S tokens at a time, as decode reads them.  The batched path has
// a high fixed cost per run however few tokens it has (it streams every expert the chunk routes to that is
// not in VRAM over PCIe) and it borrows slots it must refill after; a window costs little per token, with
// the misses on the CPU.  Each part below is decided on its own, so a long first message is read batched
// and its header still goes through the windows.  Picture rows need the batched path.
bool QfnRequest::windows_ok(int64_t a, int64_t b) {
    if ((in_slot && !solo_req) || b - a > runtime_.o.short_read) return false;   // (the verifier is bound to this request's state)
    if (runtime_.sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (runtime_.sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) through the windows: commit all of them, then give the draft layer their residuals
bool QfnRequest::read_windows(int64_t a, int64_t b, std::string& e) {
    basalt::core::progress_at("reading the prompt (verify windows), from token", a);   // not "batched"
    // every token is committed and the picks are discarded: no head sampling (see set_head_sampling)
    struct NoHeadSampling {
        basalt::core::Verifier& v;
        explicit NoHeadSampling(basalt::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
        ~NoHeadSampling() { v.set_head_sampling(true); }
    } no_head_sampling(runtime_.ver);
    std::vector<int32_t> win((size_t) runtime_.S), outw((size_t) runtime_.S), nxt((size_t) runtime_.S);
    for (int64_t q = a; q < b;) {
        if (runtime_.halted()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(runtime_.S, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) runtime_.cur[(size_t) (q + t)];
            nxt[(size_t) t] = (int32_t) runtime_.cur[(size_t) (q + t + 1)];
        }
        runtime_.drive.d.layers = 0;
        runtime_.drive.d.experts = 0;
        runtime_.drive.d.failed = false;
        if (!runtime_.ver.run(T, win.data(), q, runtime_.win_pool_fn, runtime_.win_pool_user, outw.data(), e) || runtime_.drive.d.failed) {
            if (runtime_.drive.d.failed && runtime_.drive.d.fail) e = runtime_.drive.d.fail;
            return false;
        }
        if (!runtime_.ver.commit(T, e) || (runtime_.mtp_on && !runtime_.mtp.prefill(runtime_.ver.final_R_all(), nxt.data(), T, q, e))) return false;
        if (std::fopen("C:/Users/corov/Desktop/basalt-src/looptest/loopdiag.on", "r") != nullptr) {
            const float* devR = runtime_.ver.final_R_all();
            const int64_t row = 10240;   // hc x n_embd des modells (diagnose)
            std::vector<float> h((size_t) T * row);
            if (cudaMemcpy(h.data(), devR, (size_t) T * row * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                double acc = 0; int64_t bad = 0;
                for (float x : h) { if (!std::isfinite(x)) ++bad; else acc += (double) x * x; }
                FILE* f = std::fopen("C:/Users/corov/Desktop/basalt-src/looptest/loopdiag.txt", "a");
                if (f) {
                    std::fprintf(f, "loopdiag verify-window: q=%lld T=%d R norm %.6g bad %lld\n",
                                 (long long) q, T, std::sqrt(acc / (double) h.size()), (long long) bad);
                    extern float* basalt_loop_probe_buf_host();
                    const float* pb_dev = basalt_loop_probe_buf_host();
                    static float pb_host[64 * 10240];
                    const float* pb = nullptr;
                    if (pb_dev != nullptr && q == 0 && cudaMemcpy(pb_host, pb_dev, 64 * 10240 * 4, cudaMemcpyDeviceToHost) == cudaSuccess)
                        pb = pb_host;
                    if (pb != nullptr && q == 0) {
                        const char* names[7] = {"anchor-p0", "R-mprev-p0", "mprevcopy-p0", "R-post-workspace", "R-post-crosspass", "R-mprev-p1", "R-mprev-p2"};
                        for (int s = 0; s < 7; ++s) {
                            double acc2 = 0; int64_t bad2 = 0;
                            for (int x = 0; x < 10240; ++x) {
                                const float xv = pb[(size_t) s * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad2; else acc2 += (double) xv * xv;
                            }
                            std::fprintf(f, "loopdiag probe %s: norm %.6g bad %lld\n", names[s], std::sqrt(acc2 / 10240.0), (long long) bad2);
                        }
                        for (int s = 0; s < 16; ++s) {
                            double acc3 = 0; int64_t bad3 = 0;
                            for (int x = 0; x < 10240; ++x) {
                                const float xv = pb[(size_t) (8 + s) * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad3; else acc3 += (double) xv * xv;
                            }
                            std::fprintf(f, "loopdiag p1layer %d: norm %.6g bad %lld\n", s, std::sqrt(acc3 / 10240.0), (long long) bad3);
                            double acc4 = 0; int64_t bad4 = 0;
                            for (int x = 0; x < 2560; ++x) {
                                const float xv = pb[(size_t) (24 + s) * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad4; else acc4 += (double) xv * xv;
                            }
                            std::fprintf(f, "loopdiag p1bo %d: norm %.6g bad %lld\n", s, std::sqrt(acc4 / 2560.0), (long long) bad4);
                            double acc5 = 0; int64_t bad5 = 0;
                            for (int x = 0; x < 10240; ++x) {
                                const float xv = pb[(size_t) (40 + s) * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad5; else acc5 += (double) xv * xv;
                            }
                            std::fprintf(f, "loopdiag p1mix %d: norm %.6g bad %lld\n", s, std::sqrt(acc5 / 10240.0), (long long) bad5);
                        }
                    }
                    if (pb != nullptr && q == 0) {
                        for (int s = 56; s < 58; ++s) {
                            double acc6 = 0; int64_t bad6 = 0; float mx6 = 0;
                            for (int x = 0; x < 3072; ++x) {
                                const float xv = pb[(size_t) s * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad6; else { acc6 += (double) xv * xv; if (std::fabs(xv) > mx6) mx6 = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag router-slot %d: norm %.6g max %.6g bad %lld\n", s, std::sqrt(acc6 / 3072.0), (double) mx6, (long long) bad6);
                        }
                    }
                    std::fclose(f);
                }
            }
        }
        q += T;
        runtime_.pp_reached = q;
    }
    // the batched prompt path (other streams), checkpoints and snapshots may follow: the last commit first
    if (!runtime_.ver.wait_commit(e)) return false;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - runtime_.pp_t0).count();
    std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) runtime_.pp_total, ms,
                ms > 0.0 ? 1000.0 * (double) (b - runtime_.pp_from) / ms : 0.0);
    basalt::core::progress_beat();
    std::fflush(stdout);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
