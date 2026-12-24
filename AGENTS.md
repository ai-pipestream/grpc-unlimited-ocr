# AGENTS.md: grpc-unlimited-ocr

A standalone gRPC service in the ai-pipestream parser fleet. It runs the
Unlimited-OCR 2 model on its own native engine and streams typed results.
The gRParse collector client and `GRPARSE_UNLIMITED_OCR_TARGET` wiring are
planned in design phase P4; they are not implemented in the coordinator yet.

## Read this first, in order

1. This file
2. `docs/design.md`: why it is a separate service, the engine and backend
   layout, the wire contract, phases and gates
3. `../gRParse/AGENTS.md`: the fleet rules (diskless, both remotes, typed
   protos, exit codes over greps)

## Rules for this repo

- **No inference runtime and no Python.** The forward pass is ours; vendor
  libraries are allowed only for dense matrix multiply (cuBLASLt, oneDNN,
  MPS). The single Python touch is outside the repo: goldens recorded once
  from upstream's reference and committed as data.
- **Weights are the upstream files as published,** pinned by sha256 in
  `models/MANIFEST`. Never convert, derive or commit weights.
- **The reference backend is the oracle.** Every fast backend kernel is
  tested against it. A fast backend never changes output without a
  reference-backend test showing why.
- **Typed wire only.** No JSON strings, maps or blobs on the gRPC contract.
  JSON is read only from model files at startup: the safetensors header,
  the shard index and `tokenizer.json`.
- **C++23, no god classes:** files under about 800 lines, functions under
  about 60 unless they are a flat table.
- **Tests:** plain-main executables under `tests/`, registered with CTest;
  a test that needs weights or a device exits 77 when it is absent. CUDA
  tests judge at bf16 tolerance against the reference backend; the golden
  page is token-exact on the reference backend and text-exact on CUDA.
- **CUDA build with a CUDA 12 toolkit:** `cmake -B build-cuda -DUOCR_WITH_CUDA=ON
  -DCMAKE_CUDA_HOST_COMPILER=g++-13` (nvcc 12 cannot use GCC 15 as its
  host compiler; the CUDA 13 image can).
- **Git:** `origin` = Forgejo (`git.rokkon.com/ai-pipestream`), `github` =
  GitHub. Push `origin` first, then `github`. No em dashes and no tool or
  model attribution in commit messages; docs-only commits carry
  `[ci skip]`.

## Where things are

| Path | What |
|---|---|
| `src/tensor/` | element types and conversions |
| `src/weights/` | safetensors mapping, the shard index, the architecture table |
| `src/backend/reference/` | the fp32 oracle backend: ops and the thread splitter |
| `src/model/` | SAM, CLIP, projector, page layout, page rope, block router, MoE, decoder |
| `src/runtime/` | prompt, logit policy (n-gram ban, page guard), generation loop |
| `src/image/` | PNG/JPEG decode, Pillow-exact bicubic, letterbox and tiles |
| `src/tokenizer/` | byte-level BPE decoding and special ids |
| `src/backend/cuda/` | CUDA backend: context, device arrays, graphs, the op set (`ops.cu`) and the length-independent decode-step kernels (`decode_ops.cu`) |
| `src/model/cuda/` | the vision encoder and decoder on the CUDA backend; the decode step is captured as one CUDA graph |
| `proto/` | the wire contract (`unlimitedocr/v1`) and the vendored fleet `document.proto` (never edit the vendored copies) |
| `src/output/` | the block grammar ported from upstream, the incremental block parser, HTML tables, continuation links, the Document fold |
| `src/service/` | configuration, the `Engine` interface and the real engine behind it, page intake and budgets, one document's session, the gRPC handlers |
| `src/server_main.cpp` | the server (`grpc-unlimited-ocr-server`, the image entrypoint) |
| `tools/uocr_run.cpp` | developer runner: page files in, raw model output out |
| `models/MANIFEST` | the pinned upstream files |
| `docs/design.md` | the design; keep it in step with the code |

## Reviews and merges

- A `BLOCK` means a problem in the code, and the reviewer names it: the file
  and the behaviour that is wrong. CI that has not finished, a reviewer
  standing aside or recusing, and a conflict with main are not a `BLOCK`.
- Open pull requests are brought together on the `develop` branch to integrate
  and test them. `develop` reaches main only through the approval gate.
- Reviews stay on each pull request, not on the `develop` branch.
- No script checks the approval gate in this repository yet. Every change to
  main goes through a pull request and this gate, from `develop` or directly:
  two reviews of each pull request with a `PASS` at its head, posted by two
  different reviewers who did not write it, no unresolved `BLOCK`, and green
  checks. A docs-only pull request with `[ci skip]` runs no checks; the rest
  of the gate holds for it too. Dependency bumps keep the rule that gRParse's
  `AGENTS.md` gives for them. This comes before any other line in this
  repository that says to push or merge to `main`, or that sends pull requests
  to another branch.
- A new commit alone does not resolve a `BLOCK`. Its reviewer withdraws it
  with a later `PASS`, or a reviewer of the new head says in the `PASS` that
  the finding is fixed.
- A pull request keeps main as its base, and a conflict is fixed on its own
  branch, where it is reviewed.
