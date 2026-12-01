# Basalt Loop-Adapter-Port — Arbeitsstand (für Fortsetzung)

## Ziel
basalt.exe soll `--loop-adapter ckpt_final.safetensors [--loop-passes N]` nativ akzeptieren,
wie aleshas Strata-Fork (feat/looped-qwen4exp). Adapter: C:\Users\corov\Desktop\strata-win\looped-strata\weights\hf\ckpt_final.safetensors (+ .json).

## ERLEDIGT (in diesem Arbeitsbaum, uncommitted)
1. **Kernel-Modul portiert**: `src/models/qwen4exp/loop/loop_adapter.cu` + `include/basalt/models/qwen4exp/loop/loop_adapter.hpp`
   - Namespace `basalt::models::qwen4exp::loopns`, nutzt basalts eigene bf16/f16_bits.hpp (identische API wie strata)
   - Einziger Port-Fix: `using basalt::kernels::f32_from_bf16;` nach dem Namespace-Open
   - **kompiliert und linked in basalt.exe** (150,5 MB, --loop-adapter-String im Binary verifiziert)
2. **cmake**: loop_adapter.cu in qwen4exp.cmake kernel-target
3. **CLI-Flags**: `--loop-adapter`, `--loop-passes`, `--loop-cd-omega` in flags.cpp + Options-Felder in options.hpp
4. **thread_local LoopStepContext** in loop_adapter.{hpp,cu} (`loop_step_context()`)
5. **Session-State extra slots** (decode/session.cpp): extra_q/extra_g via loop_extra_*_slots in session_bytes + session_init + qsa_states array sizing. Workspace-Puffer loop_anchor/loop_mprev [hc*n_embd] in session-arena carve + SessionState-Felder (session.hpp).
6. **Decode-Treiber** (decode/session.cpp session_token): schedule-getriebene Iteration via build_loop_schedule,
   pass-slots für gdn/qsa, workspace_entry/cross_pass_mixer vor den Schritten, anchor/mprev-Snapshots nach den Schritten.
   Setzt loop_step_context() pro Schritt.
7. **GDN-Hooks** (decode/layer.cpp): qkv (x=mixed→b.qkv), a/b (mit fused_pre de-fusion bei loop_ab), z (fused_gdn de-fusion bei loop_z), out (x=b.y→out)
8. **QSA-Hooks**: k (x→b.kcur), v (x→b.vcur), q (x→b.q_full), o (x=b.attn32→out)
9. **MoE-Router-Hook** (kMoeGate): x→b.logits nach project_bf16 in moe_route
10. **Loader-Verdrahtung** (load/qfn_run.cpp): loop_adapter_load nach ModelGeometry g0, vor Session-Carving, fatal_start_error bei Fehler

## OFFEN — exakte Restarbeit
### A. Compile-Fehler iterativ lösen (Build läuft/steht an)
- inc-build.bat, log inc-build.log. Wahrscheinliche Baustellen: ModelGeometry-Member hc/n_embd/n_layers heißen evtl. anders (geometry.hpp prüfen — hat `H=2560` Konstante, struct evtl. in basalt/core), fatal_start_error Signatur, Hook-Platzierung in Macroumgebung.

### B. Shared-Expert-Hooks (kShGate/kShUp/kShDown) — numerisch PFLICHT
- moe_shared in decode/layer.cpp delegiert an basalt::kernels::shared_expert (kernels/shared_expert.cu).
- strata-Diff: git -C strata-win/looped-strata show a264c208 -- engine/src/kernels/cuda/shared_expert.cu (nur ~16 Zeilen!)
- Hook-Punkte: gate/up-Projektion (x = shared input), down (x = swiglu-aktivierung). x_FP32-Verfügbarkeit in shared_expert.cu prüfen.

### C. PREFILL-Integration — PFLICHT für End-to-End (sonst pass≥1-States beim Decode garbage)
- prompt_session_layout in decode/session.cpp Zeile ~240: gleiche extra_q/extra_g-Behandlung + qsa_states sizing (Zeile 243-246)
- prefill/ Verzeichnis: chunked prefill Schichtenloop → build_loop_schedule iteration, mixer-ops mit n_tok=batchbreite (kernel unterstützen n_tok)
- strata-Referenz: git show a264c208 -- engine/src/prefill/prefill.cpp (144 Zeilen Diff)
- loop_lora_add_f16 für f16-aktivierungen im prefill GEMM-pfad

### D. Verifizieren/anknüpfen
- qsa_states ordinal-indexierung: build_loop_schedule liefert absolute ordinals passend zur carve-reihenfolge — bei prompt_session_layout prüfen ob qsa_ord0 offsets stimmen
- materialize_after/pending_before flags: nur für verify-engine relevant, eager-pfad ignoriert sie korrekt
- CUDA-graph capture pfade (session_capture, verify/*) NICHT integriert — loop erfordert vorerst --no-capture? NEIN: capture nimmt host-seitige layerfolge auf; loop_step_context wird zur capture-zeit gelesen und die hook-kernels werden mit-captured. ABER: die graph-capture-schleife in session_capture iteriert 0..n_layers selbst — muss ebenfalls schedule-getrieben werden! Sonst captured er den stock-plan. TODO: session_capture/session_capture_token + verify-machine auf schedule umstellen.

### E. Validierung (wenn compile+prefill stehen)
- test: basalt.exe serve mit --loop-adapter + productions-modell --no-capture zuerst
- erwartete signatur: pro-token decode-kosten steigen ~32% (64 effektive layer), hard-reasoning tokenverbrauch sinkt massiv
- vergleichs-referenz: strata-win/looped-strata messungen (ERGEBNIS-LOOPED-ADAPTER.md)

### F. WICHTIGE randbedingungen
- production C:\Users\corov\Desktop\Basalt Edition NIEMALS anfassen — custom binary bleibt in basalt-src/bin
- basalt-src war vorher dirty (serve/qfn_decode.cpp, qfn_finish.cpp, qfn_request.hpp modifiziert — production-patches, nicht clobbern!)
- build: inc-build.bat (MSVC + CUDA 13.4, sm_120)
