---
tags:
- kernel
- software
- governance
- surrogate
library_name: kernels
license: apache-2.0
---

> **SZL Holdings** · Doctrine v11 · Λ = Conjecture 1 (advisory, never "green"/theorem) · canonical [a-11-oy.com](https://a-11-oy.com)

# szl-lambda-gate

<!-- szl:header v1 -->
<!-- Native identity: szl-brand@4309f6fce89179331b0b3ed8c99494e76c5be256; Orbit v2 icon. -->
<p>
  <a href="https://github.com/szl-holdings">
    <img src="https://raw.githubusercontent.com/szl-holdings/szl-brand/4309f6fce89179331b0b3ed8c99494e76c5be256/kit/logos/orbit-v2/suite/szl-icon-32.svg" alt="SZL Holdings — Orbit v2" width="32" height="32" />
  </a>
</p>

**Control before action. Evidence after.**

[Product](https://a-11-oy.com) · [Proof](https://a11oy.net) · [GitHub organization](https://github.com/szl-holdings)
<!-- /szl:header -->

> **Source of truth** for the Kernel Hub kernel **[huggingface.co/kernels/SZLHOLDINGS/szl-lambda-gate](https://huggingface.co/kernels/SZLHOLDINGS/szl-lambda-gate)**. The `hf-kernel-publish` workflow builds `torch-ext/szl_lambda_gate` into `build/torch-cpu` and `build/torch-universal`, publishes the Hub `main` and `v1` branches, and verifies what `get_kernel(..., version=1)` serves against this repository.

**The Λ (Lambda-Spine) aggregator as a universal kernel — a non-compensatory, *advisory* governance roll-up for the Hugging Face Kernel Hub.**

> Λ is the weighted geometric mean of axis scores in `[0,1]`. Any single zeroed axis drives the whole aggregate to `0`: a conservative, non-compensatory signal. It is **advisory** — *not* proven trust, *not* a closed theorem. **Λ uniqueness = Conjecture 1, machine-checked false as stated. Theorem U is conditional**; it is never described as proven anywhere in this repo.

> **📦 Canonical kernels package (Wave D consolidation).** This repo is the **canonical SZL kernels package**. The former `szl-holdings/szl-governed-norm` (governed RMSNorm/LayerNorm) has been **folded in** here as the [`szl_lambda_gate.governed_norm`](./torch-ext/szl_lambda_gate/governed_norm) subpackage — `rms_norm`, `layer_norm`, `fused_add_rms_norm`, their SHA3-256 hash-chained governance receipts, `ReceiptChain`, `emit_receipt`, and `selfcheck()`. `szl-governed-norm` is now **DEPRECATED** and points here (it was **not deleted**; archiving is a later founder step). The norm kernels are a *different kernel family* from the Λ aggregator; folding them in does not change Λ's status (still Conjecture 1, advisory).

A universal (pure-PyTorch) kernel from [SZL Holdings](https://huggingface.co/SZLHOLDINGS). It ports the canonical Λ aggregator into a differentiable, `torch.compile`-friendly torch op, plus an advisory governance gate (Λ vs a threshold), the four carried axioms as real runtime self-checks, and pure `nn.Module` layers.

---

## Scope and data boundary

The clinical and data-acceptance boundary is UNKNOWN. The excerpt does not state that the repository is not a clinical tool, that no patient data or PHI is accepted, or that inputs are synthetic-only.

## Artifact truth card

| Field | Truthful classification |
|---|---|
| Primary artifact | **Executable software:** a pure-PyTorch weighted-geometric-mean operator, advisory gate, runtime checks, and governed-normalization compatibility package. |
| Hub tensor artifact | **Surrogate / compatibility artifact:** useful for packaging and inspection, but not evidence of a separately trained production model or broad learned capability. |
| Formal status | Runtime checks exercise A1-A4 on supplied/sample inputs. Lambda uniqueness remains **Conjecture 1, machine-checked false as stated. Theorem U is conditional**; this repository is not a formal verifier or closed proof. |
| Evidence | Source, tests, self-checks, and receipt/provenance code. Any displayed output is **SAMPLE** until independently executed. |
| Limits | No speedup, safety, trust, or deployment-readiness claim. A gate result is advisory and must be enforced by the host. |

## BLOCKED — Windows inductor matrix (C3)

GitHub Actions declared matrix (`ubuntu-latest`, Python 3.10/3.11/3.12) is green.
This host without MSVC `cl.exe` cannot run torch inductor. Tests stay in the
suite and skip when the compiler is absent; they are not deleted.

Failing/unsupported tests on Windows without `cl.exe`:

- `tests/test_lambda.py::test_torch_compile_friendly`
- `tests/test_lambda.py::test_fullgraph_lambda_aggregate`
- `tests/test_lambda.py::test_fullgraph_lambda_gate_score`
- `tests/test_lambda.py::test_fullgraph_lambda_gate_batch_score`

Measured error: `torch._inductor.exc.InductorError: RuntimeError: Compiler: cl is not found.`
No acceleration or GPU story is claimed from this matrix.

**Investor value.** This is inspectable governance substrate that makes a
conservative aggregate and its decision boundary explicit, rather than hiding
policy inside a model response.

**Evaluator path.** Pin the reviewed Hub revision below, opt in to remote code,
run `selfcheck()`, and inspect each returned field. A clean run is evidence for
that revision and environment only.

## What it is

`szl-lambda-gate` is a [Kernel Hub](https://huggingface.co/docs/kernels) kernel that computes:

\[
\Lambda(x) = \prod_i x_i^{\,w_i}, \quad \sum_i w_i = 1, \quad w_i > 0, \quad x_i \in [0,1]
\]

the **weighted geometric mean** over the last dim of an axis-score tensor. It gives you:

1. **An auditable correctness reference.** Λ is implemented in pure PyTorch, computed via logs in float32 (float64 for float64 inputs) for numerical stability, differentiable, and compared with a pure-Python reference in the test suite.
2. **An advisory governance gate.** `lambda_gate(axes, threshold=...)` returns a score plus a pass/fail mask (`Λ ≥ threshold`). `lambda_gate_batch` scores many candidate action-vectors in one call — the realistic per-inference-step agent usage.
3. **The four carried axioms as runtime self-checks.** A1–A4 (monotone, homogeneous, Egyptian-exact, bounded-by-max) are exposed as honest empirical checks plus a `selfcheck()` verdict and an adversarial falsification search.

This is a **universal kernel**: it ships no hand-tuned CUDA/Triton binary. Its differentiator is a verifiable, honestly-labeled governance aggregator — not raw FLOPs.

---

## Quickstart

## What this is NOT

- The repository is not a formal verifier or closed proof. Λ uniqueness remains Conjecture 1, machine-checked false as stated, and Theorem U is conditional.
- The Hub tensor artifact is not evidence of a separately trained production model or broad learned capability; it is a surrogate/compatibility artifact.
- The repository makes no speedup, safety, trust, or deployment-readiness claim.
- A gate result is advisory and must be enforced by the host.
- Displayed output is SAMPLE until independently executed.

```python
import torch
from kernels import get_kernel

lg = get_kernel("SZLHOLDINGS/szl-lambda-gate", version=1, trust_remote_code=True)

axes = torch.tensor([0.9, 0.8, 0.95])         # axis scores in [0,1]
score = lg.lambda_aggregate(axes)             # Λ(x) ∈ [0,1]

res = lg.lambda_gate(axes, threshold=0.5)     # ADVISORY pass/fail
print(res.score, res.passed, res.advisory)    # advisory is always True
```

### Batch gate (one call per inference step)

```python
# candidates: (..., N, k) — N candidate action-vectors, each with k axis scores
candidates = torch.rand(8, 13)
res = lg.lambda_gate_batch(candidates, threshold=0.5)
print(res.score.shape, res.passed.shape)      # (8,) (8,)
```

### Axiom self-checks

```python
verdict = lg.selfcheck()
print(verdict["all_axioms_hold"], verdict["lambda_status"])
# empirical checks on sampled inputs — NOT a proof of Λ-uniqueness
```

---

## API reference

### Functional API

| Function | Signature | Notes |
|---|---|---|
| `lambda_aggregate` | `lambda_aggregate(axes, weights=None)` | Λ over the last dim. Uniform weights when `None`. Differentiable, batched. |
| `lambda_gate` | `lambda_gate(axes, weights=None, threshold=0.5)` | ADVISORY gate → `LambdaGateResult(score, passed, threshold, advisory)`. `threshold` must lie within Λ's range `[0,1]`. |
| `lambda_gate_batch` | `lambda_gate_batch(candidates, weights=None, threshold=0.5)` | Score `(..., N, k)` candidates at once; advisory pass mask. Same `[0,1]` `threshold` domain guard. |
| `yuyay_weights` | `yuyay_weights(dtype=..., device=None)` | Canonical 13-axis uniform Λ weight vector (advisory). |

### Axiom runtime self-checks (real, verifiable — NOT a uniqueness proof)

| Function | Axiom | Description |
|---|---|---|
| `is_monotone` | A1 | Λ is non-decreasing in each axis (on the given data). |
| `is_homogeneous` | A2 | Λ(t·x) = t·Λ(x) (degree 1). |
| `is_egyptian_exact` | A3 | Λ(c,…,c) = c. |
| `is_bounded_by_max` | A4 | Λ(x) ≤ maxᵢ xᵢ. |
| `find_axiom_violation` | — | Random-search falsification attempt; returns a violating triple or `None`. |
| `selfcheck` | — | Runs A1–A4 + adversarial search, returns a verdict dict. |

### `nn.Module` layers

Pure `torch.nn.Module` subclasses (only `forward`, no custom `__init__`, no class variables) for the `kernels` layer-mapping mechanism:

| Layer | Reads from host module | Description |
|---|---|---|
| `LambdaGate` | `self.weights` (optional), `self.threshold` (default 0.5) | forward(axes) → `LambdaGateResult`. |
| `LambdaAggregate` | `self.weights` (optional) | forward(axes) → Λ(axes) tensor. |

---

## Non-compensatory zero-routing (the conservative choice)

Any axis that is zero, **or** non-finite (NaN / ±Inf), is treated as a **failing** axis and drives the whole aggregate to exactly `0`. A garbage or invalid axis must never silently pass as a "perfect" (clamped-to-1) axis, and both the output and its gradient stay finite and in `[0,1]` for every input. This is the conservative governance semantics, A4-consistent (`Λ(x) ≤ maxᵢ xᵢ`).

---

## szl.lambda/v1: the contract as data

The torch kernel above predates a written contract, and the estate carries several Λ copies that disagree on edge inputs. `szl.lambda/v1` fixes one contract as data:

| File | What it is |
|---|---|
| [`spec/szl.lambda.v1.json`](./spec/szl.lambda.v1.json) | The contract: domain, error codes and their precedence, the gate rules, and where τ comes from. |
| [`spec/lambda_v1_vectors.json`](./spec/lambda_v1_vectors.json) | Golden vectors. Floats are `f64:<hex>` (IEEE-754 bits), so NaN, ±Inf and exact values survive JSON. |
| [`reference/szl_lambda_v1.py`](./reference/szl_lambda_v1.py) | The stdlib-only reference: `lambda_v1`, `log_lambda_v1`, `gate_v1`, `LambdaV1Error(code)`. |

- **Validated, never repaired.** NaN or ±Inf, an axis outside `[0,1]`, a weight `<= 0`, `|Σw − 1| > 1e-12`, a length mismatch or an empty input each raise `LambdaV1Error` with a named `LAMBDA_*` code. Nothing is clamped, renormalised, defaulted or rounded.
- **A zero axis is a veto, not an error.** Λ = 0, log Λ = −inf, and the gate returns `NO_GO`.
- **The gate needs τ.** `gate_v1(axes, weights, tau)` has no default; the policy value is `policy_tau` (0.8) in [`frontier/model_admit_contract.v1.json`](./frontier/model_admit_contract.v1.json). It compares log Λ with log τ on the unrounded value, returns `ABSTAIN` within `TIE_EPS = 1e-9`, and returns `BLOCK` with the code on any contract error.
- **Pinned vectors.** SHA-256 over canonical JSON (sorted keys, compact separators, UTF-8), also recorded in the spec: `61bfb0410b9f0eaab0eb9f22f29cb7cb13cfde8c083fe308d895565d6ba9ebd4`. It is computed over the parsed JSON, so a CRLF checkout gives the same digest.
- **Conformance.** The reference matches every vector bit for bit. Other implementations must match every error code and verdict exactly, and each value within the vector's `value_tol`.
- **Not yet v1.** The torch `lambda_aggregate` clamps x > 1, maps NaN and ±Inf to 0 and renormalises weights; `tests/test_lambda_v1_torch_divergence.py` pins each difference. `tests/lambda_aggregator_source.py` is not canonical either.
- **Honesty.** Λ uniqueness is Conjecture 1, machine-checked false as stated. The spec records `"uniqueness": "CONJECTURE_1_NOT_USED"` because nothing in the contract relies on Conjecture 1.

Run a stdlib-only, revision-bound offline replay with
`python -B -I scripts/replay_lambda_v1.py --output <path-outside-this-checkout>`.
It checks all 60 vectors and four synthetic fail/abstain cases without writing
into the source tree. See [offline replay and regression checks](./docs/offline-lambda-replay.md).
The separate `python -m pytest -q tests/test_lambda_v1_vectors.py` suite requires pytest.

---

## What Λ IS / IS NOT — honesty (SZL Holdings doctrine)

We hold this kernel to a plain-spoken standard:

- **Λ is the weighted-geometric-mean aggregator** — a non-compensatory, **advisory** way to roll axis scores in `[0,1]` into one number.
- **Λ is NOT "proven trust" and NOT a closed theorem.** Bare A1–A5 uniqueness is **Conjecture 1, machine-checked false as stated**. Theorem U is conditional. A gate "pass" is an advisory signal, never proven trust.
- **The axiom self-checks are empirical, not a proof.** They verify the carried axioms hold for *this implementation on the given data*; finding no violation is evidence, not a uniqueness proof.
- **No fabricated benchmarks.** This is a universal kernel, not a hand-tuned binary — there are **no speedup claims** here.

### Prior art (honest attribution)

The weighted geometric mean as a *less-compensatory* composite-indicator aggregator is established practice: the UN HDI (arithmetic→geometric switch, 2010), the OECD *Handbook on Constructing Composite Indicators* (2008), and the UNECE well-being guidelines all use it "to limit the compensation effect". The veto / cut-off idea (a single failing criterion blocks a pass regardless of the others) is the ELECTRE veto threshold / satisficing minimum-threshold screen. The 13-axis conjunctive form exposed by `yuyay_weights` is SZL's own yuyay_v3 gate. None of this makes Λ proven trust; the gate is advisory.

---

## Provenance

Backed by the Lean 4 formalization [`szl-holdings/lutar-lean`](https://github.com/szl-holdings/lutar-lean) (749 declarations / 14 axioms / 163 tracked sorries), DOI [10.5281/zenodo.24239654](https://doi.org/10.5281/zenodo.24239654). **Bare A1-A5 uniqueness is Conjecture 1, machine-checked false as stated. Theorem U is conditional.**

---

## Compatibility

| Requirement | Version |
|---|---|
| Python | 3.9+ |
| PyTorch | `torch>=2.5` |
| Dependencies | Python standard library + `torch` only |

The universal-kernel constraint (stdlib + torch only) is intentional: it keeps the kernel portable, easy to audit, and free of supply-chain surprises.

---

## About SZL Holdings

SZL Holdings, founded by **Stephen Lutar**, builds governed-AI infrastructure — provenance, observability, and security tooling for AI systems. This kernel applies that governance doctrine at the level of a single PyTorch operation: a conservative, honestly-labeled, advisory aggregator. See the [SZL Holdings Hugging Face org](https://huggingface.co/SZLHOLDINGS) and the [a11oy governed-AI platform](https://a-11-oy.com).

## Citation

If you use this kernel, please cite it via the included [`CITATION.cff`](./CITATION.cff). Authored by Stephen Lutar (ORCID [0009-0001-0110-4173](https://orcid.org/0009-0001-0110-4173)).

## License

Apache-2.0 — see [`LICENSE`](./LICENSE). Copyright 2026 SZL Holdings.

---

<sub>
<b>SZL Holdings</b> · Λ = Conjecture 1 (advisory, weighted geometric mean) · bare statement false as stated; Theorem U conditional · NOT proven trust ·
<a href="https://a-11-oy.com">a-11-oy.com</a> ·
<a href="https://github.com/szl-holdings/szl-lambda-gate">github.com/szl-holdings/szl-lambda-gate</a> ·
<a href="https://huggingface.co/SZLHOLDINGS/szl-lambda-gate">huggingface.co/SZLHOLDINGS/szl-lambda-gate</a>
</sub>

---

## Presentation and current-state boundary

- [Hugging Face artifact](https://huggingface.co/SZLHOLDINGS/szl-lambda-gate)
- [Canonical GitHub source](https://github.com/szl-holdings/szl-lambda-gate)
- [SZL organization inventory](https://huggingface.co/SZLHOLDINGS)

These are navigation links, not runtime or green-status claims. The quickstart
loads the `v1` branch of the kernel repository. To pin an exact build, record the
current `v1` commit (`HfApi().list_repo_refs("SZLHOLDINGS/szl-lambda-gate",
repo_type="kernel")`) and pass it as `revision=`; commits of the model repository
are not kernel revisions. No companion Space availability is asserted here.

## Retained governed-norm compatibility contract

The immutable loading contract for the retained
`SZLHOLDINGS/szl-governed-norm` artifact is maintained in
[`hf-kernels/szl-governed-norm/README.md`](hf-kernels/szl-governed-norm/README.md).
The contract pins a real first-class Kernel Hub revision and requires explicit
remote-code trust.

---

**Explore the SZL estate:** [a11oy console](https://a-11-oy.com) · [LLM Router](https://github.com/szl-holdings/szl-router) · [Receipt format spec](https://github.com/szl-holdings/governed-receipt-spec) · [Lean proofs](https://github.com/szl-holdings/lutar-lean) · [Docs](https://github.com/szl-holdings/docs-site) · [🤗 SZLHOLDINGS](https://huggingface.co/SZLHOLDINGS)
