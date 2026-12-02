#include "run.hpp"
#include "basalt/models/qwen4exp/loop/loop_adapter.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Run run(*this, tokens, n, pos0, err);
    return run.execute();
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    // ---- the looped-core schedule: with the adapter loaded the chunk runs the core's extra passes inline;
    // the pass-entry tensor ops on R and the snapshot copies are stream-ordered between the layer calls.
    namespace loopns = basalt::models::qwen4exp::loopns;
    const bool loop_on = loopns::loop_adapter().loaded();
    const std::vector<loopns::LoopStep> plan =
        loop_on ? loopns::build_loop_schedule(g.n_layers, g.qsa_interval, LB, LE) : std::vector<loopns::LoopStep>();
    const int64_t n_steps = loop_on ? (int64_t) plan.size() : (LE - LB);
    const int64_t Dm = (int64_t) g.hc * g.n_embd;
    for (int64_t sidx = 0; sidx < n_steps; ++sidx) {
        if (loop_on) {
            const loopns::LoopStep& stp = plan[(size_t) sidx];
            // pass-entry ops on R BEFORE the step reads it (stream-ordered behind the previous step's write)
            if (stp.save_anchor_before)
                cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * Dm * 4, cudaMemcpyDeviceToDevice, m.cs);
            if (stp.run_workspace_entry)
                loopns::loop_workspace_entry(m.R_anchor, m.R_mprev, m.R, stp.pass - 1, (int) T, m.cs);
            if (stp.run_cross_pass_mixer)
                loopns::loop_cross_pass_mixer(m.R, m.R_mprev, m.R, stp.pass - 1, stp.core_step, (int) T, m.cs);
            loopns::loop_step_context().on = true;
            loopns::loop_step_context().pass = stp.pass;
            loopns::loop_step_context().core_step = stp.core_step;
            loopns::loop_step_context().layer = stp.layer;
            loopns::loop_step_context().gdn_slot = stp.gdn_slot;
            loopns::loop_step_context().qsa_slot = stp.qsa_slot;
            if (!layer(stp.layer)) return false;
            // pass-boundary snapshots AFTER the step's write completed in stream order
            if (stp.save_anchor_after)
                cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * Dm * 4, cudaMemcpyDeviceToDevice, m.cs);
            if (stp.save_mprev_after)
                cudaMemcpyAsync(m.R_mprev, m.R, (size_t) T * Dm * 4, cudaMemcpyDeviceToDevice, m.cs);
        } else {
            if (!layer(LB + sidx)) return false;
        }
    }
    if (loop_on) loopns::loop_step_context().on = false;
    return true;
}

}  // namespace basalt::prefill
