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


## UPDATE nach Session 2 (Build GRÜN, committed auf Branch feat/looped-adapter-port)

### Abgeschlossen seit dem ersten Stand
- shared_expert-Hooks (kShGate/kShUp/kShDown) in kernels/shared_expert.cu — x_f32 wurde bereits durchgereicht,
  De-Fusion des swiglu_q81-Pfades bei aktivem down-lora (gleiches Muster wie GDN)
- prompt_session_layout extra slots (decode/session.cpp)
- **basalt.exe baut grün, 0 Fehler** (150,7 MB). Flags parse-verifiziert.
- zwei commits auf feat/looped-adapter-port

### NEUE ARCHITEKTUR-ERKENNTNIS (kritisch für Fortsetzung!)
1. **session_token ist NICHT der Produktionspfad.** Produktion läuft über `session_loop` — den Host-Loop
   um die captured per-layer graphs, der auch den CPU-Expert-Pool verdrahtet. session_token hat KEINEN
   pool-hook (--no-capture verweigert sogar ohne --no-pool, siehe load/token_path.cpp:128).
2. **Konsequenz: die Loop-Integration muss in session_loop + session_capture erfolgen**, nicht (nur) in session_token.
   Die session_token-Arbeit war trotzdem nötig: dieselben Hook-Punkte gelten überall, und capture backt sie ein.
3. **Der Capture-Pfad ist freundlicher als befürchtet:** die graphs sind PER-LAYER. Der host loop kann sie
   beliebig ordnen/wiederholen! Die Loop wird also zur schedule-getriebenen Replay-Iteration.
4. **ABER: die Hook-Kernel unterscheiden sich pro Pass** (pre-folded per-pass LoRAs) ⇒ pro Core-Layer braucht
   es Graph-VARIANTEN pro Pass: capture mit gesetztem loop_step_context(pass=p) erzeugt die Variante.
   Bei T=2: 16 zusaetzliche Core-Layer-Graph-Varianten. Speicher tragbar.
5. **loop_step_context wird zur CAPTURE-Zeit gelesen** (host-seitig) — im Replay ist alles gebacken. Korrekt so.

### Exakte Restarbeit (Priorität)
1. **session_capture/session_capture_token auf Schedule umstellen** (decode/session.cpp:325-440):
   die capture-schleifen iterieren 0..n_layers — müssen build_loop_schedule folgen und pro (layer,pass)
   varianten capturen; state-slots pro step waehlen; mixer/workspace ops zwischen den layer-graphen einfuegen
2. **session_loop** (wo? — suchen, vermutlich decode/ oder load/): replay-iteration auf schedule umstellen,
   gleiche slot-logik wie session_token portiert; expert-pool wiring pro step unveraendert (physikalischer layer!)
   ACHTUNG: expert-serving/doorbell-logik erwartet layer-reihenfolge — core-layer wiederholen sich, das muss
   mit der host-seitigen expert pipeline abgestimmt werden (groesstes Risiko!)
3. **Prefill-Execution** (prefill/*): chunked prefill layer-loop auf schedule, hooks mit n_tok=chunkbreite,
   loop_lora_add_f16 fuer f16-aktivierungen, mixer mit n_tok. strata-referenz: git show a264c208 -- engine/src/prefill/prefill.cpp
4. **DANN erst validierung** via messfenster (produktion parken, test, restore)
5. MTP-drafter/dflash taps: loop_tap_pass() beachten — draft-taps duerfen nur finale passes lesen

### Validierungshürden
- VRAM: produktion nutzt 23,1/24,5GB — loop braucht zusaetzlich state-slots+graphs+adapter (~1-2GB?)
  ⇒ evtl --spec oder kv reduzieren im test
- erste validierung mit --loop-passes 2 --spec 6 (strata-referenzkonfig)

### Konkrete capture-architektur (session 2 ende)
- `session_replay` (session.cpp:426): `for l in 0..n_layers: cudaGraphLaunch(gr.execs[l])` — per-layer graph array
- **state-slot-pointer sind IN die graphs gebacken** (capture-time) ⇒ jede (layer,pass)-variante muss separat
  captured werden: capture-loop in session_capture (session.cpp:325+) iteriert den schedule, setzt
  loop_step_context + state-slot-pointer pro step, captured in gr.execs_variant[step]
- replay-seite: session_loop iteriert dann den schedule und launched execs_variant[step]; mixer/workspace
  kernels kommen als zusaetzliche launchs zwischen die graph-launches (nicht capture-pflichtig, da sie
  keine host-scalars brauchen — koennen sogar mit-captured werden wenn sie im stream liegen)
- expert-pool/doorbell: die host-seitige expert-pipeline in session_loop erwartet layer-fortschritt —
  beim loop muss sie pro VISIT den physikalischen layer bedienen (gleiche expert-ids, wiederholte besuche)

### CAPTURE-UMBau — exaktes design (session 2, implementierungsbereit aber nicht eingecheckt)
In session_capture (session.cpp:339+):
1. `loop_plan = build_loop_schedule(...)` wenn adapter geladen UND voller layer-range
2. arrays `gr.execs/gr.posts` mit schedule-groesse statt n_layers allokieren (stock: identisch, pass=0)
3. capture-schleife iteriert STEPS statt layer; pro step:
   - `loop_step_context() = {true, stp.pass, stp.core_step, stp.layer}` VOR dem capture setzen (hook-kernels backen mit richtigen pass-weights ein)
   - `gdn_point_at` auf stp.gdn_slot, qsa-state nach stp.qsa_slot waehlen (state-pointer backen ins graph!)
   - mixer/workspace/snapshot-ops innerhalb des capture-streams VOR block_layer_pre einfuegen wenn flags gesetzt — stream-reihenfolge macht sie Teil des graphen, korrekt weil replay dieselbe reihenfolge faehrt
   - snapshot-saves (save_anchor_after/save_mprev_after) ans ENDE des post-captures desselben steps
4. gr.n = n_steps; session_replay/session_loop iterieren steps statt layers
5. ACHTUNG split-mode arrays (preA/preB/preP) gleiche umindizierung
6. GROSSTES RISIKO unveraendert: expert-pool/doorbell-logik in session_loop muss pro step physikalischen layer bedienen; die pool-pipeline ist auf layer-fortschritt optimiert — core-revisits bedeuten selbe expert-ids erneut. prefetch/miss-semantik pruefen!


---

## Update — Verify-Engine-Integration (Decode-Produktionspfad), Stand dieser Session

### Implementiert (uncommitted/committed auf feat/looped-adapter-port)

1. **record.cpp — Schedule-Treiber**: `WindowRecorder::run()` iteriert jetzt den Loop-Schedule
   (`build_loop_schedule(n_layers, qsa_interval, lb_, le_)`) statt linearer Layer. Pro Step:
   `loop_step_context()` gesetzt (pass/core_step/layer/gdn_slot/qsa_slot), Snapshot-Kopies
   (save_anchor_after/save_mprev_after/save_anchor_before als cudaMemcpyAsync D2D auf `loop_anchor_`/`loop_mprev_`),
   Mixer-Ops (`loop_workspace_entry`/`loop_cross_pass_mixer` auf `R_` [T,HC*N] contiguous) stream-geordnet
   vor dem nächsten pre(). Ohne Adapter: identischer linearer Pfad.

2. **record_gdn.cpp — vollständige GDN-Hooks**: State-Slot-Indirektion (`gi_state` aus ctx.gdn_slot,
   Scratch bleibt physikalisch), Fusion-Guards (`gs_split`/`gdnf` aus bei has_gdn_l → unfused Tail-Pfad),
   Hooks: kGdnQkv nach qkv-Proj, kGdnA/kGdnB mit Materialisierung über `bf16_gemv_fp32_mmvf_multi` in
   `loop_ab_a_`/`loop_ab_b_` [T,HV] + `loop_gdn_ab_epilogue` statt fused `gdn_ab_multi`, kGdnZ nach z-Proj,
   kGdnOut auf bo_ nach Out-Proj. Auch batch_rec seg-Indizes auf Slot umgestellt.

3. **record_qsa.cpp — vollständige QSA-Hooks**: qi aus ctx.qsa_slot (KV-Cache-State pro Pass!),
   `qsaf_wide`/`qhalf` bei has_qsa_l deaktiviert (erzwingt Single-Stream-Pfad, korrekt-per-Konstruktion),
   Hooks: kQsaK/kQsaV nach den k/v-Projektionen (beide Pfade), kQsaQ nach qfull-Proj, kQsaO auf bo_.

4. **record_layer.cpp — Router + Fusion-Guards**: kMoeGate-Hook auf logits_ vor top10 (Fallback-Pfad),
   fused-hc-router aus bei has_gate_l, mid-chain aus bei Mixer-Hooks, sh_read-Fusion aus bei has_sh_l.

5. **execution.cpp — Serve-Mapping**: `loop_plan_`-Member am Window-Start aufgebaut,
   `serve_poll` mappt k→plan[k].layer, steps = plan-Größe. Doorbell-Ordinalien konsistent
   (Graph ringt pro Step einmal — Aufzeichnung und Host iterieren denselben Schedule).

6. **Puffer**: loop_anchor_/loop_mprev_ [T,HC*N] + loop_ab_a_/loop_ab_b_ [T,HV] im Device-Arena-Carve
   (lifecycle.cpp, dieselbe Lambda für Sizing+Carve).

### Bekannte Lücken (priorisiert)

1. **Shared-Expert gate/up/down-Hooks in verify**: `shared_expert_multi`/`_rows` sind monolithisch
   (swiglu+down konsumiert gate/up in derselben Aufrufkette). Benötigt: Dekomposition in separate
   Projektions-Calls (native_mmvq direkt mit wsg/wsu) + swiglu/down-Primitive. Strata-Referenz:
   shared_expert.cu Diff. SH-Read-Fusion ist bereits deaktiviert bei Hooks — der Fallback läuft,
   aber OHNE die Deltas (numerisch unvollständig!).
2. **Prefill-Execution**: ohne sie sind Pass-States beim Decode leer — End-to-end nicht funktional.
   Die chunked-prefill Integration steht noch aus (siehe ursprüngliches Design unten).
3. **pending/cvec-Semantik** in pre() (`l > 0 && !cvec().covers(l-1)`) ist physikalisch-layer-keyed;
   für pass≥1-Revisits prüfen (schedule-linear wäre step>0). Vermutlich harmlos da deferral-logik
   stream-sequentiell, aber ungeprüft.
4. **d.layers-Counter in expert_dispatch** (++d.layers linear pro Window-Layer): bei Loop-Revisits
   korrupt, falls die Residency/Usage-Tabellen darüber indizieren statt über das explizite l.
   Muss auf explizites l umgestellt werden — RISIKO für falsche Expert-Residency beim Loop!
5. **AR-Pfad** (`ar_on()` — device-side layer planning) ist unvereinbar mit Loop: bei geladenem
   Adapter muss ar deaktiviert werden (serve_poll returnt sofort wenn ar_on).
6. **MTP/DFlash draft tap**: `loop_tap_pass()`-Semantik — draft darf nur bestimmte Passes lesen.
   Ungeprüft ob Verify das respektiert.


## MUST-FIX vor Produktionsnutzung (entdeckt in Validierung 02.12.2025)

**Conversation-Cache-Regression:** Custom-Build crasht (0xFFFFFFFF) im Checkpoint-Restore-Pfad
('conversation cache: restored N tokens (checkpoint)' ist die letzte Logzeile), Release-Binary
v0.6.0 mit identischer Config+Prompts crasht NICHT. Verdacht: Loop-State-Slots in
prefill/layout.cpp vs decode session.cpp — Slot-Anzahl/Geometrie mismatch, Checkpoint
save/restore memcpy ueber Layout-Grenzen. Reproduktion: hard-probe.py Sequenz (4 verschiedene
Prompts) mit conversation-cache-mib/slots gesetzt; crash nach 2. Request. Validierung lief
mit deaktiviertem Cache — cache ist orthogonal zur Loop-Numerik, aber fuer Produktion
zwingend zu fixen. Debug-Ansatz: Slot-Zaehlung beider Layouts diffen, checkpoint copy extents pruefen.


## ROOT-CAUSE-FIX (02.12.2025): prefill bytes_needed mirror

Symptom: prefill device buffers for a chunk of 512 tokens do not fit — bei LEERER GPU, jede Chunk-Groesse.
Ursache: Prefill::bytes_needed() in prefill/layout.cpp ist eine HANDGESPIEGELTE Kopie der carve()-Sequenz.
Die Loop-Buffer R_anchor/R_mprev waren in carve() aber nicht in bytes_needed — layout_fits kappt die
Probe-Arena auf das zu kleine bytes_needed, carve laeuft immer ueber, Fit schlaegt bei JEDER Groesse fehl.
Fix: bytes_needed zaehlt die zwei T*D-Buffer jetzt konditional auf loop_adapter().loaded() mit.
Lektion: jede carve-Aenderung muss bytes_needed spiegeln.
Nebenbefund: Produktions-Waechter respawned die Produktion waehrend Messfenstern — Wächter mitparken!


## VALIDIERUNGS-ENDPUNKT (02.12.2025, ~02:40) — decode replay hang

Messfenster-Ergebnisse mit Fix-Build (5c58362):
- T1 STOCK-Kontrollarm: 4/4 PASS, 4154 tokens (zugtreffen 3081) — nahezu exakt die Strata-Referenzwerte
  (4016/3096). Der Custom-Build ist im stock-Pfad numerisch unveraendert. Crash-Familie conversation-cache
  tritt NUR mit loop-Adapter auf, nicht stock (mit cache-keys crasht auch stock — separate Regression, s.u.)
- T2 LOOPED: Adapter laedt korrekt (T=3 core=[16,32) coda=8 hooks=350 mode=gated_workspace).
  Prefill-fit OK nach bytes_needed-Fix. Verify-Capture OK: 673 programmatic dependent launches pro window
  (stock ~halbe — die zusaetzlichen sind die loop passes + mixer ops im Graphen, wie designed).
  ABER: 'the GPU did not finish a released window: ending without the CUDA teardown' — der REPLAY des
  looped window haengt. Vermutung: doorbell-Protokoll/schedule-alignment — die host-seitige serve-Schleife
  wartet auf doorbell-position k mit plan[k].layer, aber reihenfolge/timing der doorbell-writes im
  schedule-getriebenen Graphen stimmt evtl. nicht mit der host-erwartung ueberein. Alternativ: mixer-ops
  im capture lesen/schreiben falsche buffer (R_anchor/R_mprev lifetime), oder expert-pool-deadlock.
- EAGER-PFAD IST TOT: '--no-capture runs session_token, which has NO CPU expert pool hook' — der eager
  Pfad kann dieses MoE-Modell prinzipiell nicht serven. Validierung muss ueber verify-windows laufen.

NAECHSTE SESSION — konkreter debugging-plan:
1. serve_poll/execution.cpp: doorbell-write-reihenfolge im capture vs host-wait-reihenfolge im replay
   verifizieren. Der graph schreibt doorbells in SCHEDULE-reihenfolge (layer 16,17,...,31,16,17,...),
   host muss in derselben reihenfolge warten UND dem pool den physikalischen layer durchreichen (passiert
   bereits via t->d.layers). Pruefen: wartet host auf position k oder layer l? Muss position-in-schedule sein.
2. Test mit --loop-passes 2 (weniger schedule-steps) eingrenzen.
3. Diag: cuda-gdb oder printf im doorbell-wait; alternativ stream-capture der mixer-ops isolieren
   (mixer ops VOR capture auf host-seite testen?).
4. Stand ist committed: 5c58362 auf feat/looped-adapter-port. Alle infra + fixes drin.
5. Auch offen: conversation-cache regression betrifft stock+cache-keys ebenfalls (T1 crashte nach 2 requests
   MIT cache-keys, ohne keys 4/4 ok). Ev. gleiche geometrie-validation-ursache auch im restore-pfad.


## DOORBELL-ANALYSE (fuer die naechste Session, 02.12.2025)

Gepruefte Fakten:
- doorbell_publish_res_kernel INKREMENTIERT seq read-modify-write ueber PCIe pro execution — ordinal nach
  Ausfuehrungsreihenfolge, NICHT physikalischer layer. Revisits erzeugen also korrekte monotone Sequenz,
  SOLANGE jeder schedule-step genau einmal ringt.
- Host (execution.cpp serve_poll) wartet monoton want=k+1, iteriert loop_plan schedule-positionen,
  reicht physikalischen layer korrekt an pool weiter (t->d.layers).
- Die Fehlermeldung 'GPU did not finish a released window' ist ein TEARDOWN-SYMPTOM, nicht der root error —
  das window wurde vorher abgebrochen. Der eigentliche erste fehler steht frueher im log (nicht das
  timeout-format 'timed out at layer' — also evtl. kein doorbell-stall, sondern frueherer abort!).
- capture: 608 launches (1-token window) vs 673 (2-6 token) — differenz pruefen.
- WICHTIGER VERDACHT: nicht jeder schedule-step ringt zwingend — ar_on()/device_plan_/zero-doorbell-pfade
  und side-stream-gabelungen (sh_fork, dm) koennten einzelne doorbells ueberspringen oder doppelt ringen.
  Invariante die stimmen muss: anzahl doorbell-increments im capture == anzahl schedule-steps pro window.
  Debug-ansatz: in record.cpp beim capture zaehlen welche steps doorbell_publish_res erreichen vs plan.size().
- Zusaetzlich ungeprueft: resident_plan positions-argument '(uint32_t)(l - v_.lb_ + 1)' ist linear-position
  im window — bei revisits kollidieren positionen (layer 16 pass1 und pass2 liefern denselben wert).
  Bedeutung des arguments im device-plan pfad pruefen (skip_-indexierung?).


## NUMERIK-BEFUND (02.12.2025, ~03:20) — sauberer test, ehrlicher stand

Nach dm-guard-fix (7a9abda): generierung KOMPLETTIERT durch die looped engine — kein stall,
kein timeout, 60+ tokens. Der doorbell/dm-blocker ist behoben. ABER: output ist '!!!!!!!!!'
(token id 0 — logits null/NaN) in einem SAUBEREN test (port frei verifiziert, keine zombies).
Fruehere '-tests waren kontaminiert (zombie-server auf 8096) — dieser nicht.
Bedeutung: die loop-ausfuehrung laeuft strukturell, aber die numerik ist gebrochen.
Verdaechtige in reihenfolge (naechste session):
1. mixer-op-aufrufargumente: loop_workspace_entry(anchor, mprev, R_out, ...) — parameter-
   reihenfolge/belegung bei ERSTER verwendung (mprev uninitialisiert bei pass-1-entry?)
2. hook-input-breiten/strides in verify (fp32 vs fp16, xm vs attn/y-inputs — teilweise
   bereits gefixt, aber alle 13 punkte nochmal gegen strata pruefen)
3. hc-residual-handling: R ist [T, hc*n_embd] — anchor/mprev korrekt dimensioniert,
   aber die mixer semantik (welcher teil des HC-vektors?) evtl. falsch verstanden
4. die de-fusierten Pfade selbst: alpha/beta epilogue numerik
DISKRIMINATOR noch offen: stock-clean-test mit aktuellem binary (frueher kontaminiert) —
wenn stock korrekt: reines loop-numerik-problem. wenn stock auch '!!!!': regression in
den fix-commits (unwahrscheinlich — sizing/validation-only).
TEST-HYGIENE-LEKTION: kills muessen port-ownership pruefen (Get-NetTCPConnection),
nicht nur prozessnamen — zombie server.py/basalt.exe paare kontaminieren sonst ports.


## PROBLEMRAUM GESPALTEN (02.12.2025, ~03:45) — der entscheidende diskriminator

SAUBERE tests (port-hygiene verifiziert) mit demselben binary (HEAD, inkl. aller fixes):
- STOCK (t1-stock.json, kein adapter): content '4' — KORREKT. keine regression im custom build.
- LOOPED (t2-looped.json, adapter): content '!!!!!!!!!' — loop-numerik gebrochen.
Damit ist bewiesen: die '!!!!' sind ein reines LOOP-NUMERIK-problem, nichts generelles.
Die gesamte strukturelle integration funktioniert: laden, capture, schedule, doorbell,
generation-completion. Offen ist NUR die mathematische korrektheit der loop-ausfuehrung:
mixer-ops, hook-inputs, state-slots, pass-semantik — alles gegen die strata-referenz
(aeBF1cfa in looped-strata) zeile fuer zeile abgleichen. Primaerverdacht: workspace-entry/
cross-pass-mixer argumentbelegung oder pass-1-semantik (duerfen hooks/mixer in pass 1 feuern?).


## SESSION 02.12.2025 (spaet) — materialisierungs-fix drin, numerik weiter offen, spur verfeinert

### gefunden + gefixt (commit nach 7a9abda): das deferred writeback
das hyper-connection-residual in verify nutzt LAZY writeback: der FFN-write liegt nach post() in
bo/inj2 und wird erst im ERSTEN READ des naechsten layers gefoldet (gr_read_group apply).
strata-referenz (engine/src/core/verify.cpp ~3139): bei materialize_after-steps wird gr_write
EXPLIZIT angewendet BEVOR anchor/mprev-copies und mixer R lesen. implementiert in record.cpp
(finaler layer ausgenommen — der materialisiert bereits in post(), record_moe.cpp:208),
pending-fold in record_layer.cpp:54-59 jetzt schedule-aware ueber loop_step_context().pending_before.
ERGEBNIS: numerik weiterhin '!!!!' — materialisierung war notwendig aber nicht hinreichend.

### entscheidende eingrenzung: der erste token ist bereits falsch
der allererste generierte token kommt aus den PREFILL-logits — er ist bereits '!'. damit ist der
prefill mindestens so verdaechtig wie verify. pass-0-analyse: in pass 0 feuern keine hooks
(ausser coda 32-39, by design), keine mixer, slots = stock-ordinale (verifiziert: ordinal-raeume
von build_loop_schedule base_gdn/base_qsa und verifys gdn_idx/qsa_idx sind IDENTISCH aufgebaut,
record_inputs.cpp:99-108 vs loop_adapter.cu:1029-1036). die korruption entsteht also in den
revisit-passes (1/2) — in prefill UND decode.

### verbleibende verdaechtige, gerankt (naechste session, in dieser reihenfolge):
1. STATE-SLOT-INDEXING inkonsistenz in record_gdn.cpp: zeile 42 nutzt (gi_state - ss.gdn_ord0),
   zeilen 172/195 nutzen gi_state DIREKT fuer seg-indexing. wenn ord0 != 0 oder die extra-slots
   (pass>=1) ausserhalb des window-relativen bereichs liegen, lesen die revisits falsche states.
   zusaetzlich: prefill-seeding der extra-slots muss mit verify-indexing uebereinstimmen —
   beide seiten auf dieselbe ordinal-basis pruefen. hohe prioritaet: genau dieses fehlerbild
   (pass 0 sauber, revisits korrupt).
2. QSA kv-cache slots fuer pass>=1: gleiche frage wie 1, fuer die qsa-seite.
3. hook-input-strides im einzelnen: y_h ld_pad existiert in strata (ld_y bei grossen chunks),
   in basalt nicht — vermutlich ok. alle 13 verify-hooks gegen strata core/verify.cpp zeile
   fuer zeile (2007/2038/2049/2096/2377/2431/2704/2740) — inputs, widths, ld.
4. gs_eff/gm_eff pass-indexierung: pass-1 semantik verifiziert korrekt.
5. instrumentierung statt statik: residual-normen je pass-boundary ausgeben (nan-check),
   first-divergenz lokalisieren. strata-binary als referenz_parallel laufen lassen.

### methodische lehre dieser session
produktion parken/restore + build + test zyklus kostet ~15 min — testzyklen sind das knappe
gut. vor dem naechsten test ALLE kandidaten statisch pruefen und in einem batch fixen.

## 2026-12-02 (Session 4) — In-Graph-Sonden: Korruption lokalisiert auf Pass-1-Core-Layer

### Architektur-Korrektur (wichtig fuer alle weiteren Arbeiten)
Der Serving-Pfad verarbeitet Prompts NICHT ueber die Prefill-Klasse, sondern ueber
**Verify-Windows** (`serve/prompt_windows.cpp` → `runtime_.ver.run(T, win.data(), q, ...)`).
Sämtliche Prompt-Verarbeitung laeuft damit durch die captured CUDA-Graphen. Instrumentierung
in `prefill/run.cpp` feuert nur beim Load-Warm-up, nie bei Requests.

### Messtechnik (wiederverwendbar)
- `looptest/loopdiag.on` (Trigger-Datei) aktiviert zur Compile-/Laufzeit:
  - In-Graph-D2D-Proben in `decode/verify/record.cpp` (capture-legal, D2H ist es NICHT —
    bricht den Capture mit "hc_fused_read: operation failed due to a previous error")
  - Probe-Puffer: 24 Slots x 10240 floats, Device-Speicher, Allokation MUSS vor
    cudaStreamBeginCapture passieren (pre-touch in capture.cpp — hidden cudaMalloc im
    Capture ist illegal und zeigt sich erst als mysterioeser downstream-Fehler)
  - Auslese host-seitig in `serve/prompt_windows.cpp` nach jedem Fenster; ACHTUNG:
    grosszuegige Arrays static machen — 983 KB auf dem Thread-Stack = EXCEPTION_STACK_OVERFLOW
    (Windows 1MB-Stack-Limit)

### Validierte Messwerte (erster Prompt-Window, q=0)
```
anchor-p0:        norm 0.692 bad 0     ← pass-0-mitte gesund
R-mprev-p0:       norm 0.924 bad 0     ← pass-0-ende gesund (stock-vergleichbar)
mprevcopy-p0:     norm 0.924 bad 0     ← kopie bitidentisch korrekt
R-post-crosspass: norm 0.719 bad 0     ← pass-1 layer-17-eintritt NOCH GESUND
R-mprev-p1:       norm 0     bad 10240 ← pass-1-ende TOTAL-NaN
R-post-workspace: norm 0     bad 10240 ← pass-2-eintritt (ueberschrieben) total-NaN
```
Stock-Kontrolle durch denselben Messpfad: norm 0.3-1.6, bad 0, Verdict '4' — Messung validiert.

### Eingrenzung
Die Korruption entsteht **innerhalb der Pass-1-Core-Layer 17..31** (core_step 1..15):
Eintritt pass-1 gesund, Ende pass-1 total-NaN. Pass 0 ist numerisch sauber, Mixer-Inputs
und Workspace-Entry-Mathe produzieren am pass-1-Eintritt finite Werte.

### Bereits widerlegte Hypothesen (alle statisch geprueft, keine weiteren Tests noetig)
- loop_adapter.cu ist eine EXAKTE Transkription der Strata-Referenz (diff: nur Namespace)
- loop_adapter.hpp ebenso (Konstanten/Struct-Layout identisch)
- Loader-Mathe (b_eff/pass_delta/gs_eff/gm_eff/tanh) identisch zur Referenz
- Kernel-Chunking korrekt (kChunkTok=256, T=6 << Limit; keine Workspace-Overflows)
- GDN/QSA-Slot-Arithmetik in-bounds: extra-GDN-Ordinale folgen der Basisrange,
  gdn_alloc/qsa_alloc decken sie; qsa_states[]-Indizierung konsistent
- xm-Semantik (fp32-Aktivierung vor Quantisierung) konsistent mit Referenz
- Hook-Aufrufsignaturen (Inputs/Strides/Widths) stimmen in GDN und QSA-O ueberein
- Adapter-Gewichte selbst: finite, plausible Skalen (kein NaN-Checkpoint)

### ROOT-CAUSE-FIX 3 (uncommitted, im Test): QSA-Scratch-OOB fuer Pass-Slots
Die Pass-1-Layer-Sonden lokalisierten die Korruption exakt: Layer 16-18 (GDN) gesund,
**Layer 19 — der erste QSA-Layer des Cores — explodiert** (norm 1.06e+11, dann total-NaN).
Ursache: zwei ordinal-indizierte Verify-Scratch-Buffer waren nur fuer die Basis-QSA-Ordinale
dimensioniert, werden aber mit dem Pass-Slot-Ordinal qi indiziert (pass 1/2 → qi 10..17):
- `idx_raw_L_` war `nQ * T * ID` (nQ=10 Basis), Indexierung `+ qi * MT * ID` → OOB-**WRITE**
  des Indexer-GEMV in die Nachbar-Carve-outs (logits_/w_/ids_)
- `tail_snap_` war `nQ * TS`, Indexierung `+ qi * TS` in kv_post/commit → OOB read+write
Fix in verify/lifecycle.cpp: beide Buffer auf `max(nQ, qsa_ord0 + qsa_alloc)` dimensioniert
(die tatsaechliche Slot-Gesamtzahl der Session inkl. Loop-Extras).
Lernen: jede per-Ordinal indizierte Verify-Resource braucht die Loop-Slot-Gesamtzahl.

### Ergebnis nach OOB-Fix 3 (Test diag12)
```
p1layer 0-3 (Layer 16-19): norm ~0.72, bad 0   ← GESUND inkl. erstem QSA-Layer!
p1layer 4   (Layer 20):    norm 8.6e+10 bad 9276 ← Explosion jetzt HIER
p1layer 5-15:              total NaN
```
Der OOB-Fix war real und notwendig (erster QSA-Layer jetzt sauber), aber nicht hinreichend.

### WICHTIGste methodische Erkenntnis fuer die naechste Session
Die Mid-Pass-Sonden messen R OHNE den pending FFN/Attention-Write (lazy writeback —
materialize_after greift nur an Snapshot/Mixer/Exit-Steps, nicht mid-pass!). Probe 3
(Layer 19, gesund) beweist daher NICHT, dass Layer 19s Output sauber ist: der Write liegt
zum Messzeitpunkt noch in bo/inj2 und wird erst beim ersten Read von Layer 20 gefoldet.
Damit ist Layer 19 (erster Pass-1-QSA) weiterhin der Hauptverdaechtige — die Explosion
zeigt sich erst nach dem Fold in Layer 20. Konkrete naechste Schritte:
1. Sonde auf v_.bo_ NACH dem QSA-Layer 19 in pass 1 legen (der Attention-Write selbst)
2. Die Attention-Mechanik des Pass-1-QSA pruefen: kv_post/q_post mit Slot-Ordinalen,
   indexer block_pos/tail-Evolution im Revisit, position semantics
3. Kandidaten-Restliste: QSA-Indexer-Auswahl liest falsche Bloecke im Revisit-Slot;
   qsa_positions/steps je Slot; sh_expert/sh-lora pfad (kShGate/kShUp/kShDown hooks)

## 2026-12-02 (Session 5) — bo_-Sonden: Explosion entsteht IN Layer 20, nicht vererbt

### Neue Messdaten (diag13)
```
p1layer 3 (QSA 19): R 0.725 bad 0, bo 0.0113 bad 0   ← layer 19 komplett gesund!
p1layer 4 (GDN 20): R 8.6e+10, bo 1.5e+11 bad 2319   ← layer 20s eigene rechnung explodiert
```
Layer 19 (QSA) produziert gesunde Outputs — die Explosion entsteht INNERHALB der
Layer-20-Ausfuehrung. GDN-Layer 16-18 identischer Typ bleiben gesund.

### Widerlegt in dieser Session (kostenlose statische Checks)
- Adapter-Gewichte core_steps.0-5: alle max < 0.11, kein NaN — checkpoint gesund
- mixer delta_kappa alle steps: max ~0.02 — gesund
- qsa_state_zero nullt KV-pools, idx_tail, idx_dead, idx_pooled — auch extra-slots
- Hook-Struktur uniform: GDN-steps = linear_attn.*, QSA-steps = self_attn.*, alle + mlp.gate/shared_expert

### Verbl. Hypothesen (p1mix-Sonden diskriminieren in diag14)
- H-A: mixer[4]-output korrupt (obwohl gewichte gesund → dann inputs/mprev-korruption durch OOB)
- H-B: fold-inj2-injektion des QSA-writes korrupt (inj2 nicht durch bo-sonden erfasst!)
- H-C: layer-19-pass-1 schreibt OOB in GDN-state von layer 20 (page_table/kv_append der extra-slots)
- H-D: strata indexiert GDN-scratch per SLOT-ordinal (gi = stp.gdn_slot, verify.cpp:1937) mit
  nG+extras-sizing, basalt per physischem ordinal mit basis-sizing — semantik-differenz offen

## 2025-12-02 (Session 3): Ablations-Matrix — die LoRA-Hook-Ausführung ist die Korruptionsquelle, alle Integrationsdetails verifiziert

### Die entscheidende Ablation-Matrix (jede Zeile ein Testzyklus, Sonden an allen Pass-1-Layern)

| Konfiguration | Ergebnis |
|---|---|
| Referenz (alles aktiv, passes=3) | Layer 16-19 gesund (0.715-0.725), Explosion ab Layer 20 (8.6e+10) |
| Mixer ablatiert | Explosion wandert zu Layer 19 — der Mixer MASKIERT die R-Korruption nur (er überschreibt R frisch) |
| Mixer + QSA-Hooks ablatiert | Explosion an Layer 18 — Zündkpunkt wandert je nach Konfiguration |
| **Mixer + ALLE LoRA-Hooks ablatiert** | **ALLE Pass-1-Layer gesund (0.712 durchgehend, inkl. QSA-Layer 19!)** |
| passes=2 (Referenz-Produktionseinstellung) | identische Korruption — Pass-Anzahl entfällt als Ursache |

### Bewiesene Schlussfolgerungen

1. **Revisit-Mechanik ist sauber**: Workspace-Entry, Extra-State-Slots, Attention-Mechanik der Pass-1-Slots, HC-Materialisierung — alles numerisch gesund (Test 4).
2. **Die loop_lora_add-Ausführung ist die Korruption.** Der Early-Return-Test ist airtight: die Ablation ließ den de-fused Pfad aktiv (has_qsa_l blieb true), nur die Kernel wurden übersprungen.
3. Die Korruption ist **diffus-systematisch** über alle Hook-Typen: klein genug, dass Layer 16-18 oberflächlich gesund wirken, aufschaukelnd über 2-4 Layer bis zur Explosion.
4. **Adapter-Fakten** (ckpt_final.json): trainiert für num_passes=4, lora_alpha=32/rank=16 (Scale 2.0, in b_eff eingebacken), per_pass_conditioning, lora_moe_router=true, coda_lora_layers=8, mixer/entry_rank=128. dflash_bridges sind trainingsseitig — die Engine nutzt sie nicht (in keiner der beiden Engines vorhanden).

### Ausgeschlossen in dieser Session (alle gegen Strata verifiziert)

- Kernel-Datei loop_adapter.cu ist exakte Transkription (Diff: nur Namespace)
- lora()-Lookup-Indizierung inkl. pass-1-Basis und Coda/pass-0-Guards identisch
- num_passes-Semantik + clamp_slot-Clamping der pass_delta/rem_delta-Slots
- Hook-Positionen: kQsaQ vor q/gate-Split+norm_rope auf qfull (NH*2*HD), kQsaK/V vor norm_rope auf kcur/vcur, kMoeGate nach Router-GEMV vor top10 — alle übereinstimmend
- xm=v_.mixed_ contiguous [T,N], stride N; n=T in verify; Streams sequentiell (qsaf_wide hat !has_qsa_l)
- gr_write-Materialisierungs-Argumente identisch zu record_moe:208; GrShapes{n_embd,hc,hc_lr}
- lora_alpha wird vom Loader selbst aus dem Sidecar-JSON gelesen (ckpt_final.json vorhanden)
- dflash_bridges entfallen (trainingsseitig, in keiner Engine implementiert)

### Verbleibende Verdächtige (gerankt für nächste Session)

1. **Router-Logits-Geometrie**: NE=512 — der Router-Hook schreibt in logits_ mit stride NE. Wenn logits_ im Verify nicht [T,NE] contiguous ist oder die Fusion (w_sgi-Aux-Pfad) bei aktivem Hook nicht de-fused, landet das Delta falsch. HINWEIS: strata konditioniert `w_sgi` auf `!has_gate_l` — die LFUSE-Fusion muss bei Hook deaktiviert sein. Basalts record_layer.cpp:134-137 hat has_gate_l — aber ob alle Fusionspfade es respektieren, ist nicht verifiziert.
2. **Doppelte/verschachtelte Hook-Ausführung in Restfusionspfaden**: irgendein fused-Zweig, der bei aktiven Hooks weiterläuft und die Projektion doppelt oder in falscher Reihenfolge rechnet.
3. **Direkte Delta-Vermessung** (nächster Sonden-Schritt): Norm der Hook-Ausgabe (z.B. logits nach Router-Hook, qkv nach QkvHook) in Pass 1 Layer 16 — hook-on vs hook-off. Delta sollte O(1) sein bei alpha/rank=2. Wenn riesig oder NaN: direkte Hook-Miscomputation, dann Geometrie der betroffenen Tensoren im Detail.
4. **xkcd-Test der letzten Instanz**: strata-engine mit identischer Sonden-Instrumentierung — Ground truth pro Layer.

### Nachtrag Session 3 (spaet): Router-Sonde pass-1 layer 16

- Router-Logits NACH dem kMoeGate-Hook: **norm 6.76, max 12.5, bad 0** — finite und plausibel
- xm-Input: norm 0.73, max 3.9 — gesund
- Der Hook FEUERT und produziert oberflaechlich sinnvolle Werte — keine direkte Miscomputation
  (keine NaN, keine Explosion am Hook selbst)
- Dennoch: Explosion einige Layer spaeter (1e11 bei layer 18/19 je nach Konfiguration)
- Sonden-Fallstrick dokumentiert: Slots 40-55 = p1mix-Range — neue Sonden muessen ab 56 liegen
  (Buffer jetzt 64 Slots); Slots 48/49 waren faelschlich Mixer-NaN-Überschreibungen

### Konsequenz fuer die naechste Session — die zwei verbleibenden Hypothesen

1. **Positions-/Layout-Mismatch der Hook-Outputs**: die LoRA-Deltas landen an falschen Positionen
   innerhalb der Zieltensoren (z.B. q/k/v-Anordnung in qkv, Gate-/Up-Aufteilung, Experten-Ordnung).
   Magnituden bleiben plausibel, aber die Semantik ist verschoben -> diffuse Korruption. Test:
   Delta-Vermessung an Tensoren mit bekannter Struktur, Vergleich hook-on vs hook-off an gleicher Stelle.
2. **Numerische Umgebungs-Differenz**: basalts Verify erzeugt minimal andere Aktivierungen als strata
   (Fusions-Reihenfolgen, Norm-Eps), die das Basismodell nicht stören, aber die trainierten
   Loop-Dynamiken kippen. Test: strata-engine mit derselben Sonden-Instrumentierung als Ground truth —
   einmalig teuer, aber danach ist jede Schicht vergleichbar.
