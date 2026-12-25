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

## Pull requests, reviews and merges

- A draft is work in progress. No CI builds it, because every build here compiles gRPC first.
- Every pull request shows its receipts: the tests its author wrote for it, and
  the run in which they passed. A reviewer's `PASS` means that the reviewer
  checked that those tests really exercise the function and its edge cases.
- A pull request with green checks, two real reviews and no open finding goes
  straight into main, and main is merged into `develop` afterwards. It gets the
  whole CI. It needs no new run when its last one is recent and main has hardly
  changed since.
- `develop`, which is based on main, is for changes that need testing together.
- A pull request that is ready is merged into one of the two. Whoever merges it
  closes its issues, with what proves them done. What is found on the way is
  fixed in the same pull request, not put into a follow-up issue.
- The long CI does not run on the way into `develop`. `scripts/ci-plan.sh` lists what runs
  when, except that its `compile` builds nothing here and that `ci.yml` itself
  plans a push to main: it builds what is not the merged branch as it was. Run
  the tests on your own machine before you call a pull request ready.
- A docs-only pull request with `[ci skip]` runs no checks; the rest of these
  rules holds for it too.
- The merged version on `develop` gets two to three review passes, by how
  complex it is, from different reviewers who did not write it. They are posted
  on the pull request from `develop` to main. It is merged with two `PASS`
  verdicts at its head, no unresolved `BLOCK`, and green checks. If main has
  something that `develop` lacks, it is merged into `develop` first. Afterwards
  `develop` is brought up to main.
- Dependency bumps keep the rule that gRParse's `AGENTS.md` gives for them.
- A pull request that breaks `develop` is reverted there, and the rest goes on
  without it.
- Nothing is pushed to main. An urgent fix is a pull request like any other.
- A reviewer may fix a draft, and says so in a comment on it before starting.
- A `BLOCK` means a problem in the code, and the reviewer names it: the file
  and the behaviour that is wrong. CI that has not finished, a reviewer
  standing aside or recusing, and a conflict are not a `BLOCK`.
- A new commit alone does not resolve a `BLOCK`. Its reviewer withdraws it
  with a later `PASS`, or a reviewer of the new head says in the `PASS` that
  the finding is fixed.
- No test is removed or weakened to make any of this pass.
- No script checks these rules in this repository yet. They come before any
  other line in it about pushing to `main` or merging it, here or on Forgejo.
