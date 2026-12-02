#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/loop/loop_adapter.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"
#include <string>
#include <cstdio>

namespace {
// in-graph loop diagnostics: probe copies recorded into the capture land in pinned memory at replay.
float* loop_probe_buf() {
    static float* buf = [] {
        float* b = nullptr;
        if (std::fopen("C:/Users/corov/Desktop/basalt-src/looptest/loopdiag.on", "r") != nullptr) {
            cudaMalloc(&b, 192 * 10240 * sizeof(float));
            cudaMemset(b, 0, 192 * 10240 * sizeof(float));
        }
        return b;
    }();
    return buf;
}
// probe slots: 0 anchor(pass0 l15) 1 R@mprev-pass0 2 mprev-copy@pass0 3 R-after-workspace-entry
//              4 R-after-first-crosspass 5 R@mprev-pass1 6 R@mprev-pass2 7 R final-coda-entry
void loop_probe(int slot, const float* dev, int64_t floats, cudaStream_t cs) {
    float* buf = loop_probe_buf();
    if (buf != nullptr && dev != nullptr)
        cudaMemcpyAsync(buf + (size_t) slot * 10240, dev, (size_t) floats * 4 > 10240 * 4 ? 10240 * 4 : (size_t) floats * 4,
                        cudaMemcpyDeviceToDevice, cs);
}
}
float* basalt_loop_probe_buf_host() { return loop_probe_buf(); }
void basalt_loop_probe_pub(int slot, const float* dev, int64_t floats, cudaStream_t cs) { loop_probe(slot, dev, floats, cs); }

namespace basalt::core {
using namespace verify_detail;

// The decode window's overlap structure (all always on): in windows of 2+ tokens the shared expert's side kernels run
// at the greatest stream priority, so their blocks are scheduled ahead of the routed experts' queued blocks; in windows
// of 1-2 tokens a GDN layer's z projection is forked at that priority beside the qkv projection; the MoE route is
// split (CUDA0's plan and q8_1 rows on the main stream, the ring for the peer card and the CPU pool on a stream of its
// own) with the hc read's router items writing the FFN input's q8_1 rows and the gate/up launch building CUDA0's plan
// itself; the combine runs as the wait kernel's programmatic dependent.  A QSA layer's K, V and the indexer key/query
// run on branches of their own beside the query projection; its block scores skip a window whose selections are all
// the identity; the head's hyper-connection read does every column in one launch; layer 1's PLE takes two launches;
// the attention's merge also writes the output projection's q8_1 rows.  The attention's hc read writes the
// projections' q8_1 rows, and a GDN layer's qkv and z projections are one dense_tc_pair launch.

// ================================ THE WINDOW, AS CAPTURED ================================
//
// The stream is ordered pre(0) | post(0) pre(1) | post(1) pre(2) | ...: each layer's mixer and router, then its
// experts and combine, with the next layer's mixer launched behind them.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    WindowRecorder recorder(*this, T, cs, err);
    return recorder.run();
}

bool Verifier::WindowRecorder::run() {
    using namespace basalt::kernels;
    if (!inputs()) return false;
    fuse_head_gr = (v_.le_ == g.n_layers) && (v_.head_ != nullptr && v_.head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    // ---- the looped-core schedule: with the adapter loaded the window records the core's extra passes
    // inline, so the captured graph IS the looped execution (the schedule is static for a fixed T).
    namespace loopns = basalt::models::qwen4exp::loopns;
    const bool loop_on = loopns::loop_adapter().loaded();
    const std::vector<loopns::LoopStep> plan =
        loop_on ? loopns::build_loop_schedule(g.n_layers, g.qsa_interval, v_.lb_, v_.le_) : std::vector<loopns::LoopStep>();
    const int64_t n_steps = loop_on ? (int64_t) plan.size() : (v_.le_ - v_.lb_);
    auto layer_of = [&](int64_t s) -> int64_t { return loop_on ? plan[(size_t) s].layer : v_.lb_ + s; };
    auto set_ctx = [&](int64_t s) {
        if (!loop_on) return;
        const loopns::LoopStep& stp = plan[(size_t) s];
        loopns::loop_step_context().on = true;
        loopns::loop_step_context().pass = stp.pass;
        loopns::loop_step_context().core_step = stp.core_step;
        loopns::loop_step_context().layer = stp.layer;
        loopns::loop_step_context().gdn_slot = stp.gdn_slot;
        loopns::loop_step_context().qsa_slot = stp.qsa_slot;
        loopns::loop_step_context().pending_before = stp.pending_before ? 1 : 0;
    };
    const int64_t hcn = (int64_t) g.hc * g.n_embd;
    if (loop_on) {   // window-start probe: the first pass-1 GDN slot's state before any layer of this window runs
        for (const auto& stp2 : plan) {
            if (stp2.pass == 1 && stp2.gdn_slot >= 0) {
                SessionState& ssx = *v_.ss_;
                const uint64_t gf = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                    (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
                float* stx = ssx.gdn_state + (size_t) (stp2.gdn_slot - ssx.gdn_ord0) * gf;
                loop_probe(96, stx, 10240, cs);
                float* st0 = ssx.gdn_state + (size_t) (12 - ssx.gdn_ord0) * gf;   // pass-0 state of the same layer (gi 12 = layer 16)
                loop_probe(97, st0, 10240, cs);
                std::printf("GDNDBG winstart probe slot %lld\n", (long long) stp2.gdn_slot);
                break;
            }
        }
    }
    set_ctx(0);
    step_idx = 0;
    if (!pre(layer_of(0))) return false;
    for (int64_t s = 0; s < n_steps; ++s) {
        step_idx = s;
        if (!post(layer_of(s))) return false;
        if (loop_on && s == n_steps - 1) {
            loop_probe(7, v_.R_, hcn, cs);   // head-input token 0
            loop_probe(103, v_.R_ + hcn, hcn, cs);   // head-input token 1
            loop_probe(104, v_.R_ + 2 * hcn, hcn, cs);   // head-input token 2
        }
        if (loop_on) {
            // materialize first: the deferred FFN write sits in bo/inj2 and would otherwise be missing
            // from (or corrupted by) the snapshots and pass-entry mixer ops below. the schedule sets
            // materialize_after on exactly the steps whose residual is read by them.
            // the final layer materializes inside post() itself (record_moe, for the head) — folding
            // it again here would apply its write twice
            if (plan[(size_t) s].materialize_after && plan[(size_t) s].layer != g.n_layers - 1) {
                const basalt::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
                for (int t = 0; t < T; ++t)
                    basalt::kernels::gr_write(v_.R_ + (size_t) t * hcn, v_.bo_ + (size_t) t * g.n_embd,
                                              v_.inj2_ + (size_t) t * g.hc, gs, v_.R_ + (size_t) t * hcn, cs);
            }
            // pass-boundary snapshots: the residual after this step, stream-ordered behind its post
            if (plan[(size_t) s].save_anchor_after)
                cudaMemcpyAsync(v_.loop_anchor_, v_.R_, (size_t) T * hcn * 4, cudaMemcpyDeviceToDevice, cs);
            if (plan[(size_t) s].save_mprev_after)
                cudaMemcpyAsync(v_.loop_mprev_, v_.R_, (size_t) T * hcn * 4, cudaMemcpyDeviceToDevice, cs);
            if (plan[(size_t) s].save_anchor_after)
                loop_probe(0, v_.R_, hcn, cs);
            if (plan[(size_t) s].save_mprev_after && plan[(size_t) s].pass == 0) {
                loop_probe(1, v_.R_, hcn, cs);
                loop_probe(2, v_.loop_mprev_, hcn, cs);
            }
            if (plan[(size_t) s].save_mprev_after && plan[(size_t) s].pass == 1)
                loop_probe(5, v_.R_, hcn, cs);
            if (plan[(size_t) s].save_mprev_after && plan[(size_t) s].pass == 2)
                loop_probe(6, v_.R_, hcn, cs);
            if (plan[(size_t) s].pass == 1 && plan[(size_t) s].core_step >= 0 && plan[(size_t) s].core_step < 16) {
                loop_probe(8 + plan[(size_t) s].core_step, v_.R_, hcn, cs);
                loop_probe(24 + plan[(size_t) s].core_step, v_.bo_, hcn, cs);
                if (plan[(size_t) s].core_step <= 3) {
                    loop_probe(108 + plan[(size_t) s].core_step, v_.R_ + hcn, hcn, cs);   // token 1 nach cs0..cs3
                    loop_probe(120 + plan[(size_t) s].core_step, v_.R_ + 2 * hcn, hcn, cs);   // token 2 nach cs0..cs3
                    loop_probe(124 + plan[(size_t) s].core_step, v_.R_ + 5 * hcn, hcn, cs);   // token 5 nach cs0..cs3
                }
                if (plan[(size_t) s].core_step <= 3)
                    loop_probe(112 + plan[(size_t) s].core_step, v_.inj2_, hcn, cs);   // inj2 nach cs0..cs3
            }
            // qkv-vergleich pass0/pass1 am ersten qsa-layer (19): attention-input-magnituden
            if (plan[(size_t) s].pass == 1 && plan[(size_t) s].core_step == 3) {
                loop_probe(56, v_.qcur_, hcn, cs);
                loop_probe(57, v_.kcur_, hcn, cs);
                loop_probe(58, v_.vcur_, hcn, cs);
                loop_probe(59, v_.qfull_, hcn, cs);
            }
            if (plan[(size_t) s].pass == 0 && plan[(size_t) s].layer == 19) {
                loop_probe(60, v_.qcur_, hcn, cs);
                loop_probe(61, v_.kcur_, hcn, cs);
                loop_probe(62, v_.vcur_, hcn, cs);
                loop_probe(63, v_.qfull_, hcn, cs);
            }
        }
        if (s + 1 < n_steps) {
            if (loop_on) {
                const loopns::LoopStep& nx = plan[(size_t) s + 1];
                set_ctx(s + 1);
                // the pass-entry tensor ops on R, stream-ordered before the next step's pre
                if (nx.save_anchor_before)
                    cudaMemcpyAsync(v_.loop_anchor_, v_.R_, (size_t) T * hcn * 4, cudaMemcpyDeviceToDevice, cs);
                if (nx.run_workspace_entry && std::fopen("C:/Users/corov/Desktop/basalt-src/looptest/wsoff.on", "r") == nullptr)
                    loopns::loop_workspace_entry(v_.loop_anchor_, v_.loop_mprev_, v_.R_, nx.pass - 1, T, cs);
                if (nx.run_cross_pass_mixer && std::fopen("C:/Users/corov/Desktop/basalt-src/looptest/mixeroff.on", "r") == nullptr)
                    loopns::loop_cross_pass_mixer(v_.R_, v_.loop_mprev_, v_.R_, nx.pass - 1, nx.core_step, T, cs);
                if (nx.run_workspace_entry)
                    loop_probe(3, v_.R_, hcn, cs);
                else if (nx.run_cross_pass_mixer && nx.pass == 1 && nx.core_step == 1)
                    loop_probe(4, v_.R_, hcn, cs);
                if (nx.run_cross_pass_mixer && nx.pass == 1 && nx.core_step >= 0 && nx.core_step < 16)
                    loop_probe(40 + nx.core_step, v_.R_, hcn, cs);
                if (nx.pass == 1 && nx.core_step == 0) {
                    loop_probe(105, v_.R_ + hcn, hcn, cs);   // token 1 am pass-1-eintritt
                    loop_probe(106, v_.R_ + 2 * hcn, hcn, cs);   // token 2 am pass-1-eintritt
                    loop_probe(107, v_.R_ + 5 * hcn, hcn, cs);   // token 5 am pass-1-eintritt
                }
            }
            step_idx = s + 1;
            if (!pre(layer_of(s + 1))) return false;
        }
    }
    if (lz_open) cudaStreamWaitEvent(cs, v_.lz_join_, 0);
    if (v_.le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = v_.hand_out_;
        copy_from_mapped(hout, v_.R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, v_.bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, v_.inj2_, (int64_t) T * HC, cs);
        if (!v_.batch_rec_ && v_.next_ != nullptr && v_.next_->m_flag_ != nullptr) signal_flag(v_.next_->m_flag_ + 12, 1, cs);
        return true;
    }
    return head();
}

}  // namespace basalt::core
