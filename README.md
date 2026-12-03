# BosnianBasalt Looped — recurrent-depth inference for Qwen3.8-Flash-Next

**Engine port by** [![X](https://img.shields.io/badge/@Krypto__Whitehat-000000?logo=x&logoColor=white&style=flat)](https://x.com/Krypto_Whitehat) **— follow the project on X for
updates, measurements and upcoming validation runs.**

<p align="center"><img src="docs/img/frontend.gif" alt="The web UI while a reply streams" width="720"></p>

This project marries two pieces of independent engineering: **Basalt**, the Blackwell-native
inference engine by Jesús Gulfo, and the **looped-core adapter** trained by alesha-pro — the first
publicly available recurrent-depth overlay for a frozen 125B MoE model. Neither project was built
for the other. This repository contains the engine work that makes them run together.

## The idea in one paragraph

A transformer normally passes through its layers exactly once per token. The looped adapter changes
that for the reasoning core: layers 16–31 run **twice**, so the model effectively thinks with 64
layers instead of 48 — a 268 MB overlay trained for exactly this purpose, with LoRA hooks, a
workspace entry operation and a cross-pass mixer, while every base weight stays frozen. The second
pass costs compute time per token, but the model settles onto correct reasoning paths far earlier.
On hard problems that trade favors you heavily: measurably fewer derailed thinking loops, fewer
tokens burned, correct answers sooner.

## Measured results

Independent evaluation by the adapter's author (vLLM FP8, H200, 731 paired problems, 64k cap —
see his model card for the full table and every raw trace):

| Benchmark | stock | looped | delta |
|---|---|---|---|
| LiveCodeBench v6 | 77.7 % | **85.7 %** | **+8.0 pp** |
| thinking tokens across all 731 evals | 8.10 M | **5.33 M** | **−34.2 %** |
| 64k truncations (LCB) | 30 | **11** | −63 % |
| GPQA-Diamond | 91.4 % | 91.4 % | parity at **−37.3 %** tokens |

Our own measurements on consumer hardware (RTX 5090, temp 0, hard reasoning problems, controlled
comparison with the reference engine):

| problem | stock tokens | looped tokens |
|---|---|---|
| train-meeting logic puzzle | 3096 | **991 (−68 %)** |
| inclusion-exclusion | 464 | **355 (−23 %)** |
| diophantine equation | 217 | **160 (−26 %)** |
| **all four hard problems, wall-clock** | 41.0 s | **29.5 s (−28 %)** |

Same correct answers in both arms — the loop simply stops circling. On easy prompts there is
nothing to save, so you only pay the depth tax; the adapter earns its keep on reasoning, coding
and agentic work.

## What this fork adds to Basalt — built by [![X](https://img.shields.io/badge/@Krypto__Whitehat-000000?logo=x&logoColor=white&style=flat)](https://x.com/Krypto_Whitehat)

Recurrent depth is not a weight you can just load — the engine must re-execute layers with
per-pass state. That support did not exist in Basalt and is what this repository provides:

- loop scheduling in prefill and in speculative verify decode (pass 0, pass 1, then coda)
- per-pass GDN and QSA state slots with commit replay on accepted windows
- the adapter's LoRA hooks across QSA, GDN and MoE-router layers, plus workspace entry and
  the cross-pass mixer, ported into the engine's CUDA path
- expert-plan ring synchronization keyed by schedule step — the subtle correctness constraint
  without which pass 1 consumes stale expert routing (our hardest bug; the validation trail
  is in `looptest/LOOPDEBUG-STAND.md`)

Verified on RTX 5090: correct coherent generation at spec 2 and spec 6, 100 % draft acceptance,
no regression in the non-loop path (159.6 tok/s single-sequence decode, unchanged).

## Using it

1. Build this branch like any Basalt checkout (`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`
   then `cmake --build build -j`), or take the upstream release binary layout as a reference.
2. Get the adapter weights — MIT-licensed, by alesha-pro. **Please prefer his original source**,
   it is where his download counts live:

   ```sh
   hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json --local-dir ./looped-adapter
   ```

   A mirror rides along in this repo's [releases](../../releases) for convenience.
3. Point your model config at it — see `looptest/t2-looped.json` for a complete working example:

   ```json
   {
     "spec": 6,
     "loop-passes": 2,
     "loop-adapter": "/path/to/ckpt_final.safetensors"
   }
   ```

`loop-passes 1` at runtime gives you exact stock behavior back whenever you want maximum speed
over depth. Detailed documentation: [README-LOOPED.md](README-LOOPED.md).

## Honest limitations

- Validated for single-sequence decoding. Batched windows (several sequences per verify window)
  need a small extension of the ring indexing that is documented but not yet implemented.
- The deep integration is specific to the qwen4exp architecture (Qwen3.8-Flash-Next); other
  Basalt models are unaffected and run exactly as upstream.
- Numbers labeled as the adapter author's were measured on FP8 datacenter weights; quantized
  consumer setups should expect the same direction of effect, not necessarily identical magnitude.

## Credits

- [![X](https://img.shields.io/badge/@Krypto__Whitehat-000000?logo=x&logoColor=white&style=flat)](https://x.com/Krypto_Whitehat) — the engine port itself: loop scheduling,
  per-pass state management, the CUDA integration and the expert-plan ring fix that made it
  correct. This repository is his work; follow him on X for measurements and updates.

- **alesha-pro** — trained the adapter and wrote the reference implementation in his Strata fork.
  The cleverness is his; we ported it. [His HuggingFace](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
  carries the full training details and all 731 raw eval traces.
- **jasontitus** — the MIT-licensed loopedqwen architecture the adapter builds on.
- **Jesús Gulfo** — Basalt itself, MIT-licensed, the engine this fork extends.
  His upstream project lives at [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt).

Everything here is MIT-licensed, as are all three parent works.
