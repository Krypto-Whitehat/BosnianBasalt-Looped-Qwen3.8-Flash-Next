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
                    static float pb_host[192 * 10240];
                    const float* pb = nullptr;
                    if (pb_dev != nullptr && q == 0 && cudaMemcpy(pb_host, pb_dev, 192 * 10240 * 4, cudaMemcpyDeviceToHost) == cudaSuccess)
                        pb = pb_host;
                    if (pb != nullptr && q == 0) {
                        const char* names[8] = {"anchor-p0", "R-mprev-p0", "mprevcopy-p0", "R-post-workspace", "R-post-crosspass", "R-mprev-p1", "R-mprev-p2", "R-head-in-t0"};
                        for (int s = 0; s < 8; ++s) {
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
                        for (int cs2 = 0; cs2 < 8; ++cs2) {
                            static const char* gn[4] = { "state", "hb", "gate", "y" };
                            for (int k = 0; k < 4; ++k) {
                                const int sl = 64 + cs2 * 4 + k;
                                double acc9 = 0; int64_t bad9 = 0; float mx9 = 0;
                                for (int x = 0; x < 10240; ++x) {
                                    const float xv = pb[(size_t) sl * 10240 + (size_t) x];
                                    if (!std::isfinite(xv)) ++bad9; else { acc9 += (double) xv * xv; if (std::fabs(xv) > mx9) mx9 = std::fabs(xv); }
                                }
                                std::fprintf(f, "loopdiag p1gdn-%s cs%d: norm %.6g max %.6g bad %lld\n", gn[k], cs2,
                                             std::sqrt(acc9 / 10240.0), (double) mx9, (long long) bad9);
                            }
                        }
                        for (int sl2 = 96; sl2 < 97; ++sl2) {
                            double acc8 = 0; int64_t bad8 = 0; float mx8 = 0;
                            for (int x = 0; x < 10240; ++x) {
                                const float xv = pb[(size_t) sl2 * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad8; else { acc8 += (double) xv * xv; if (std::fabs(xv) > mx8) mx8 = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag p1winstart-state: norm %.6g max %.6g bad %lld\n", std::sqrt(acc8 / 10240.0), (double) mx8, (long long) bad8);
                        }
                        for (int sl3 = 97; sl3 < 98; ++sl3) {
                            double acc8b = 0; int64_t bad8b = 0; float mx8b = 0;
                            for (int x = 0; x < 10240; ++x) {
                                const float xv = pb[(size_t) sl3 * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad8b; else { acc8b += (double) xv * xv; if (std::fabs(xv) > mx8b) mx8b = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag p0winstart-state: norm %.6g max %.6g bad %lld\n", std::sqrt(acc8b / 10240.0), (double) mx8b, (long long) bad8b);
                        }
                        const struct { int sl; const char* nm; } kvps[5] = {{98, "kcur-proj"}, {99, "kcur-hook"}, {100, "vcur-proj"}, {101, "vcur-hook"}, {102, "xm-input"}};
                        for (int z = 0; z < 5; ++z) {
                            double accz = 0; int64_t badz = 0; float mxz = 0;
                            for (int x = 0; x < 10240; ++x) {
                                const float xv = pb[(size_t) kvps[z].sl * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++badz; else { accz += (double) xv * xv; if (std::fabs(xv) > mxz) mxz = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag p1qsa-%s: norm %.6g max %.6g bad %lld\n", kvps[z].nm, std::sqrt(accz / 10240.0), (double) mxz, (long long) badz);
                        }
                                                for (int sl4 = 103; sl4 < 192; ++sl4) {
                            
                            double acc4 = 0; int64_t bad4 = 0; float mx4 = 0;
                            for (int x = 0; x < 10240; ++x) {
                                const float xv = pb[(size_t) sl4 * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad4; else { acc4 += (double) xv * xv; if (std::fabs(xv) > mx4) mx4 = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag aux-slot %d: norm %.6g max %.6g bad %lld\n", sl4, std::sqrt(acc4 / 10240.0), (double) mx4, (long long) bad4);
                        }
for (int sl5 = 8; sl5 < 62; ++sl5) {
                            double acc5 = 0; int64_t bad5 = 0; float mx5 = 0;
                            for (int x = 0; x < 2560; ++x) {
                                const float xv = pb[(size_t) sl5 * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad5; else { acc5 += (double) xv * xv; if (std::fabs(xv) > mx5) mx5 = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag tk-slot %d: norm %.6g max %.6g bad %lld\n", sl5, std::sqrt(acc5 / 2560.0), (double) mx5, (long long) bad5);
                        }
                        for (int s = 56; s < 64; ++s) {
                            double acc6 = 0; int64_t bad6 = 0; float mx6 = 0;
                            for (int x = 0; x < 3072; ++x) {
                                const float xv = pb[(size_t) s * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad6; else { acc6 += (double) xv * xv; if (std::fabs(xv) > mx6) mx6 = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag router-slot %d: norm %.6g max %.6g bad %lld\n", s, std::sqrt(acc6 / 3072.0), (double) mx6, (long long) bad6);
                        }
                    }
                        for (int sl6 = 128; sl6 < 140; ++sl6) {
                            double acc6 = 0; int64_t bad6 = 0; float mx6 = 0;
                            for (int x = 0; x < 1024; ++x) {
                                const float xv = pb[(size_t) sl6 * 10240 + (size_t) x];
                                if (!std::isfinite(xv)) ++bad6; else { acc6 += (double) xv * xv; if (std::fabs(xv) > mx6) mx6 = std::fabs(xv); }
                            }
                            std::fprintf(f, "loopdiag qkv-slot %d: norm %.6g max %.6g bad %lld\n", sl6, std::sqrt(acc6 / 1024.0), (double) mx6, (long long) bad6);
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
