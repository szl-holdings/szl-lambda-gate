# SPDX-License-Identifier: Apache-2.0
# (c) 2026 SZL Holdings - Stephen P. Lutar - ORCID 0009-0001-0110-4173
"""Portability chain over recorded szl.lambda/v1 gate runs (FA4/TK lane).

Doctrine (inherits the kernel's honesty box):
- FAIL-CLOSED. Every structural doubt is a typed ChainError with a stable
  code, or an honest kernel refusal recorded verbatim; nothing is waived.
- PARITY IS COMPUTED, NEVER ASSERTED. A record carries no report parameter:
  the recorded report is produced by RUNNING the engine itself
  (szl_lambda_gate.lambda_v1_gate / lambda_v1, the strict szl.lambda/v1
  entry), and every verification re-runs the engine and compares canonical
  bytes. Every outcome the engine honestly produces is valid recorded
  evidence: a MEASURED gate run (verdicts GO / NO_GO / ABSTAIN) and every
  BLOCK refusal the kernel surfaces (LAMBDA_* codes, verbatim) are
  first-class; reproducing the same outcome is a parity PASS. No
  manufactured green -- a BLOCK case is recorded as exactly that BLOCK,
  never upgraded to GO.
- DETERMINISTIC PROJECTION. Records carry the engine's deterministic
  projection of each case: verdict, code, the float64 score (value + exact
  bit pattern via float.hex()), the validated tau, advisory flag, and the
  agreement code of the raising entry lambda_v1 (which raises LambdaV1Error
  with the same code the gate BLOCKs with). No tensor objects, no
  ephemeral state, no host paths enter a record. Re-running the same cases
  re-measures the engine and must reproduce the projection byte-exactly on
  the same host; cross-host float-bit wobble fails closed by design (the
  comparison is exact, never tolerance-waived).
- PROBE-FREE VERIFICATION. verify_receipts re-runs the engine in-package.
  No network, no clock, no environment probes gate the verdict. The chain
  is sealed with an honest UNSIGNED_HONEST signature: this module never
  signs anything, and signature material other than UNSIGNED_HONEST fails
  closed.
- RUN-RELATIVE PATHS. Artifact paths are run-relative POSIX paths. Windows
  backslashes are normalized to "/", drive prefixes and absolute paths are
  refused, traversal components are refused. No Windows path ever enters
  canonical bytes.
- NON-FINITE INPUTS ARE REFUSED AT THE SPEC BOUNDARY. Case specs carrying
  NaN/Infinity can never be sealed into canonical bytes at all (the chain
  hashes with allow_nan=False), so they fail closed as
  CASES_NONFINITE_REFUSED / CASES_TYPE_REFUSED at validation. The engine's
  own non-finite refusal is still reachable and recorded verbatim via the
  nonfinite_axis case flag (runtime-injected NaN -> BLOCK /
  LAMBDA_NONFINITE_AXIS), never manufactured into a verdict.
- HONESTY BOUNDARY (inherited from the engine): Lambda uniqueness is
  Conjecture 1 (machine-checked false as stated; Theorem U conditional).
  A gate GO is ADVISORY, never proven trust. production_admission stays
  NOT_EVALUATED by construction, and a parity-PASS receipt authorizes
  nothing: no trust, no admission, no promotion.
- wall_ms timings are REPORTED, never gating.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import torch

from . import PROVENANCE
from ._v1 import (
    ABSTAIN,
    BLOCK,
    ERROR_CODES,
    GO,
    TYPE_INVALID as LAMBDA_TYPE_INVALID,
    LambdaV1Error,
    SCHEMA,
    TAU_INVALID,
    VERDICTS,
    lambda_v1,
    lambda_v1_gate,
)

__all__ = [
    "CHAIN_KIND",
    "ChainError",
    "GENESIS",
    "LABELS_HONESTY",
    "LAMBDA_STATUS",
    "PRODUCTION_ADMISSION",
    "RUN_SCHEMA",
    "UNSIGNED_HONEST",
    "build_chain",
    "build_synth_rundir",
    "canonical",
    "make_record",
    "normalize_relpath",
    "probe_engines",
    "probe_machine",
    "record_id",
    "replay_record",
    "run_report",
    "strict_load",
    "synth_fixture_set",
    "verify_receipts",
]

CHAIN_KIND = "szl-lambda-gate/portability-chain/v1"
RUN_SCHEMA = "szl.lambdagate-gate-run/v1"
GENESIS = "0" * 64  # chain-local genesis idiom: 64 zeros, FA4/TK lane contract
PRODUCTION_ADMISSION = "NOT_EVALUATED"
LAMBDA_STATUS = PROVENANCE["lambda_status"] + " - untouched by this module"
UNSIGNED_HONEST = (
    "UNSIGNED_HONEST: sha256 integrity fingerprints, never signatures; "
    "this module never signs anything"
)

SYNTH_SPEC_FLAGS = (
    "go_case",
    "zero_veto",
    "below_tau",
    "numeric_tie",
    "block_tau_invalid",
    "block_axis_out_of_range",
    "block_weight_sum",
    "block_length_mismatch",
    "block_type_invalid",
    "block_nonfinite_axis",
    "empty_cases",
)

_CASE_FIELDS = ("case_id", "axes", "weights", "tau", "nonfinite_axis", "axes_raw")

LABELS_HONESTY = {
    "labels": {
        "recorded_report": "engine-computed, embedded verbatim, never a parameter",
        "parity": "recomputed by re-running the engine on every verify; exact canonical-bytes comparison, never tolerance-waived",
        "score_hex": "exact float64 bit pattern of the engine's score, float.hex(); part of the recorded report",
        "inputs": "sha256 over strict canonical record bytes, keyed by run-relative POSIX path",
        "self_hash": "sha256 over canonical chain bytes with self_hash blanked",
        "signature": "UNSIGNED_HONEST: this module never signs; anything else fails closed",
        "wall_ms": "reported, never gating",
        "production_admission": "NOT_EVALUATED; no receipt authorizes trust, admission, or promotion",
        "lambda_status": "Conjecture 1 (machine-checked false as stated; Theorem U conditional) - untouched; no receipt proves or upgrades Lambda",
    }
}


class ChainError(Exception):
    """Fail-closed structural error with a stable code."""


def _sha256_hex(data) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> bytes:
    """Canonical bytes: sorted keys, tight separators, utf-8, NaN refused upstream."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _strict_canon(obj) -> bytes:
    """Canonical bytes refusing NaN/Infinity and non-JSON values."""
    try:
        json.dumps(obj, allow_nan=False)
    except ValueError as exc:
        raise ChainError("NONFINITE_REFUSED") from exc
    except TypeError as exc:
        raise ChainError("CANON_TYPE_REFUSED") from exc
    try:
        return canonical(obj)
    except TypeError as exc:
        raise ChainError("CANON_TYPE_REFUSED") from exc
    except ValueError as exc:
        raise ChainError("NONFINITE_REFUSED") from exc


def _bad_constant(name):
    raise ChainError("STRICT_LOAD_NONFINITE")


def strict_load(text):
    """JSON load refusing duplicate keys, NaN and Infinity. Fail-closed."""

    def _no_dupes(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise ChainError("STRICT_LOAD_DUPLICATE_KEY")
            seen.add(key)
        return dict(pairs)

    if not isinstance(text, str):
        raise ChainError("STRICT_LOAD_MALFORMED")
    try:
        return json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_bad_constant)
    except ChainError:
        raise
    except Exception as exc:
        raise ChainError("STRICT_LOAD_MALFORMED") from exc


def normalize_relpath(path) -> str:
    """Run-relative POSIX path; backslashes normalized, drives refused."""
    if not isinstance(path, str) or not path:
        raise ChainError("RELPATH_MALFORMED")
    if ":" in path:
        raise ChainError("RELPATH_DRIVE_PREFIX_REFUSED")
    if path.startswith("/") or path.startswith("\\"):
        raise ChainError("RELPATH_ABSOLUTE_REFUSED")
    norm = path.replace("\\", "/")
    if norm.startswith("/"):
        raise ChainError("RELPATH_ABSOLUTE_REFUSED")
    parts = norm.split("/")
    if ".." in parts:
        raise ChainError("RELPATH_TRAVERSAL_REFUSED")
    if any(part == "" for part in parts):
        raise ChainError("RELPATH_MALFORMED")
    return norm


def _hash_is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _is_real_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_cases(value, where):
    """Fail-closed case-spec validation for a gate run."""
    if not isinstance(value, (list, tuple)):
        raise ChainError(where + ":CASES_MALFORMED")
    checked = []
    seen = set()
    for entry in value:
        if not isinstance(entry, dict):
            raise ChainError(where + ":CASE_MALFORMED")
        for field in _CASE_FIELDS:
            if field not in entry:
                raise ChainError(where + ":CASE_MISSING_FIELD:" + field)
        case_id = entry["case_id"]
        if not isinstance(case_id, str) or not case_id:
            raise ChainError(where + ":CASE_ID_MALFORMED")
        if case_id in seen:
            raise ChainError(where + ":DUPLICATE_CASE_ID:" + case_id)
        seen.add(case_id)
        for flag in ("nonfinite_axis", "axes_raw"):
            if not isinstance(entry[flag], bool):
                raise ChainError(where + ":FLAG_NOT_BOOL:" + case_id + ":" + flag)
        for seq_name in ("axes", "weights"):
            seq = entry[seq_name]
            if not isinstance(seq, list):
                raise ChainError(where + ":SEQ_NOT_LIST:" + case_id + ":" + seq_name)
            for v in seq:
                if not _is_real_number(v):
                    raise ChainError(where + ":NUMBER_MALFORMED:" + case_id + ":" + seq_name)
        if not _is_real_number(entry["tau"]):
            raise ChainError(where + ":TAU_MALFORMED:" + case_id)
        try:
            json.dumps(entry, allow_nan=False)
        except ValueError as exc:
            raise ChainError(where + ":CASES_NONFINITE_REFUSED:" + case_id) from exc
        except TypeError as exc:
            raise ChainError(where + ":CASES_TYPE_REFUSED:" + case_id) from exc
        checked.append(dict(entry))
    return checked


def _tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def run_report(cases):
    """RUN the engine over a case spec and return its report verbatim.

    The report is whatever the engine honestly produces: a MEASURED gate
    run (GO / NO_GO / ABSTAIN with their codes, including the honest
    ZERO_VETO and NUMERIC_TIE outcomes) or a BLOCK refusal with the
    kernel's own LAMBDA_* code, recorded verbatim. The raising entry
    lambda_v1 is also run and its LambdaV1Error code recorded, proving the
    two entries agree. Nothing is coerced, summarized, or upgraded.
    """
    checked = _validate_cases(cases, "RUN")
    results = {}
    for case in checked:
        axes_in = list(case["axes"])
        weights_arg = _tensor(case["weights"])
        if case["axes_raw"]:
            axes_arg = axes_in  # raw container -> engine BLOCK LAMBDA_TYPE_INVALID
        else:
            axes_arg = _tensor(axes_in)
            if case["nonfinite_axis"] and axes_arg.numel() > 0:
                axes_arg = axes_arg.clone()
                axes_arg[0] = float("nan")  # runtime-injected; never in spec bytes
        res = lambda_v1_gate(axes_arg, weights_arg, case["tau"])
        score = None if res.score is None else float(res.score)
        entry = {
            "state": "MEASURED",
            "verdict": res.verdict,
            "code": res.code,
            "score": score,
            "score_hex": None if score is None else score.hex(),
            "tau": res.tau,
            "advisory": bool(res.advisory),
        }
        try:
            lambda_v1(axes_arg, weights_arg)
            entry["lambda_v1_error_code"] = None
        except LambdaV1Error as exc:
            entry["lambda_v1_error_code"] = exc.code
        results[case["case_id"]] = entry
    return {
        "schema": RUN_SCHEMA,
        "state": "MEASURED",
        "engine": SCHEMA,
        "results": results,
    }


def _validate_record_shape(record, where):
    if not isinstance(record, dict):
        raise ChainError(where + ":RECORD_MALFORMED")
    for field in ("relpath", "cases", "recorded_report"):
        if field not in record:
            raise ChainError(where + ":RECORD_MISSING_FIELD:" + field)
    normalize_relpath(record["relpath"])
    _validate_cases(record["cases"], where)
    if not isinstance(record["recorded_report"], dict):
        raise ChainError(where + ":RECORD_REPORT_MALFORMED")


def make_record(relpath, cases):
    """Build a record by RUNNING the engine. No report parameter."""
    rel = normalize_relpath(relpath)
    checked = _validate_cases(cases, "RECORD")
    return {
        "relpath": rel,
        "cases": checked,
        "recorded_report": run_report(checked),
    }


def record_id(record) -> str:
    """Deterministic record identity: sha256 over strict canonical bytes."""
    _validate_record_shape(record, "RECORD")
    return _sha256_hex(_strict_canon(record))


def replay_record(record):
    """Re-run the engine in-package and COMPUTE parity. Never trusted."""
    _validate_record_shape(record, "REPLAY")
    replayed = run_report(record["cases"])
    parity = canonical(replayed) == canonical(record["recorded_report"])
    return {"relpath": record["relpath"], "parity": bool(parity), "replayed_report": replayed}


def _validate_spec(spec, where):
    if not isinstance(spec, dict):
        raise ChainError(where + ":SPEC_MALFORMED")
    for flag in SYNTH_SPEC_FLAGS:
        if flag not in spec:
            raise ChainError(where + ":SPEC_MISSING_FLAG:" + flag)
        if not isinstance(spec[flag], bool):
            raise ChainError(where + ":SPEC_FLAG_NOT_BOOL:" + flag)
    for key in spec:
        if key not in SYNTH_SPEC_FLAGS:
            raise ChainError(where + ":SPEC_UNKNOWN_FLAG:" + key)


def build_chain(records, spec, prev=GENESIS):
    """Seal records into an honest unsigned chain."""
    _validate_spec(spec, "BUILD")
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ChainError("BUILD:NO_RECORDS")
    if not isinstance(prev, str) or len(prev) != 64:
        raise ChainError("BUILD:PREV_MALFORMED")
    seen = set()
    inputs = {}
    checked = []
    for record in records:
        _validate_record_shape(record, "BUILD")
        rel = record["relpath"]
        if rel in seen:
            raise ChainError("BUILD:DUPLICATE_RELPATH:" + rel)
        seen.add(rel)
        checked.append(record)
        inputs[rel] = _sha256_hex(_strict_canon(record))
    chain = {
        "kind": CHAIN_KIND,
        "spec": spec,
        "inputs": inputs,
        "records": checked,
        "prev": prev,
        "signature": UNSIGNED_HONEST,
        "production_admission": PRODUCTION_ADMISSION,
        "lambda_status": LAMBDA_STATUS,
        "labels": LABELS_HONESTY["labels"],
        "self_hash": "",
    }
    chain["self_hash"] = _sha256_hex(_strict_canon(chain))
    return chain


def verify_receipts(chain):
    """Fail-closed, probe-free verification: re-run the engine in-package."""
    t0 = time.monotonic()
    fail_reasons = []

    def verdict(decision):
        return {
            "decision": decision,
            "fail_reasons": fail_reasons,
            "n_audited": n_audited,
            "parity_pass": parity_pass,
            "wall_ms": reported_ms,
            "production_admission": PRODUCTION_ADMISSION,
            "lambda_status": LAMBDA_STATUS,
        }

    n_audited = 0
    parity_pass = 0
    reported_ms = None

    if not isinstance(chain, dict):
        raise ChainError("VERIFY:CHAIN_MALFORMED")
    if chain.get("kind") != CHAIN_KIND:
        raise ChainError("VERIFY:KIND_MISMATCH")
    if chain.get("signature") != UNSIGNED_HONEST:
        fail_reasons.append("SIGNATURE_NOT_UNSIGNED_HONEST")

    spec = chain.get("spec")
    inputs = chain.get("inputs")
    records = chain.get("records")
    prev = chain.get("prev")
    self_hash = chain.get("self_hash")

    spec_ok = True
    try:
        _validate_spec(spec, "VERIFY")
    except ChainError as exc:
        spec_ok = False
        fail_reasons.append(str(exc))
    if not _hash_is_hex64(prev or ""):
        fail_reasons.append("PREV_MALFORMED")
    if not _hash_is_hex64(self_hash or ""):
        fail_reasons.append("SELF_HASH_MALFORMED")

    recomputed = dict(chain) if isinstance(chain, dict) else {}
    if recomputed:
        recomputed["self_hash"] = ""
        try:
            expect = _sha256_hex(_strict_canon(recomputed))
        except ChainError as exc:
            expect = None
            fail_reasons.append("CHAIN_NONFINITE:" + str(exc))
        if expect is not None and self_hash != expect:
            fail_reasons.append("SELF_HASH_MISMATCH")

    if not isinstance(inputs, dict):
        fail_reasons.append("INPUTS_MALFORMED")
    if not isinstance(records, list) or not records:
        fail_reasons.append("RECORDS_MALFORMED")
        records = []

    seen = set()
    for index, record in enumerate(records):
        where = "VERIFY:RECORD[%d]" % index
        try:
            _validate_record_shape(record, where)
        except ChainError as exc:
            fail_reasons.append(str(exc))
            continue
        rel = record["relpath"]
        if rel in seen:
            fail_reasons.append(where + ":DUPLICATE_RELPATH")
            continue
        seen.add(rel)
        n_audited += 1
        try:
            rendered = _sha256_hex(_strict_canon(record))
        except ChainError as exc:
            fail_reasons.append(where + ":NONFINITE:" + str(exc))
            continue
        if not isinstance(inputs, dict) or inputs.get(rel) != rendered:
            fail_reasons.append(where + ":INPUT_HASH_MISMATCH")
            continue
        try:
            outcome = replay_record(record)
        except ChainError as exc:
            fail_reasons.append(where + ":REPLAY:" + str(exc))
            continue
        if outcome["parity"]:
            parity_pass += 1
        else:
            fail_reasons.append(where + ":PARITY_FAIL")

    if spec_ok and isinstance(inputs, dict) and seen:
        for rel in inputs:
            if rel not in seen:
                fail_reasons.append("VERIFY:INPUT_ORPHAN:" + str(rel))

    reported_ms = round((time.monotonic() - t0) * 1000.0, 3)
    decision = "VERIFIED" if not fail_reasons else "REJECTED"
    return verdict(decision)


def _case(case_id, axes, weights, tau, nonfinite_axis=False, axes_raw=False):
    return {
        "case_id": case_id,
        "axes": list(axes),
        "weights": list(weights),
        "tau": tau,
        "nonfinite_axis": bool(nonfinite_axis),
        "axes_raw": bool(axes_raw),
    }


def synth_fixture_set(spec):
    """Deterministic fixtures chosen by bool flags.

    Every fixture is fully offline: the engine runs in-process and its
    deterministic projection replays identically. Honest kernel BLOCK
    refusals are valid recorded evidence recorded verbatim -- reproducing
    them is a parity PASS, never a manufactured green. The empty_cases
    fixture records the engine's honest zero-case run (state MEASURED,
    results {}) verbatim.
    """
    _validate_spec(spec, "SYNTH")
    fixtures = []
    if spec["go_case"]:
        fixtures.append(("go", [_case("go", [0.9, 0.8, 0.95], [0.4, 0.3, 0.3], 0.5)]))
    if spec["zero_veto"]:
        fixtures.append(("zero_veto", [_case("zero_veto", [0.9, 0.0, 0.95], [0.4, 0.3, 0.3], 0.5)]))
    if spec["below_tau"]:
        fixtures.append(("below_tau", [_case("below_tau", [0.4, 0.3], [0.5, 0.5], 0.9)]))
    if spec["numeric_tie"]:
        fixtures.append(("numeric_tie", [_case("numeric_tie", [0.5], [1.0], 0.5)]))
    if spec["block_tau_invalid"]:
        fixtures.append(("block_tau_invalid", [_case("block_tau_invalid", [0.9], [1.0], 0.0)]))
    if spec["block_axis_out_of_range"]:
        fixtures.append(("block_axis_out_of_range", [_case("block_axis_out_of_range", [1.5, 0.5], [0.5, 0.5], 0.5)]))
    if spec["block_weight_sum"]:
        fixtures.append(("block_weight_sum", [_case("block_weight_sum", [0.9, 0.8], [0.5, 0.6], 0.5)]))
    if spec["block_length_mismatch"]:
        fixtures.append(("block_length_mismatch", [_case("block_length_mismatch", [0.9, 0.8, 0.7], [0.5, 0.5], 0.5)]))
    if spec["block_type_invalid"]:
        fixtures.append(("block_type_invalid", [_case("block_type_invalid", [0.9], [1.0], 0.5, axes_raw=True)]))
    if spec["block_nonfinite_axis"]:
        fixtures.append(("block_nonfinite_axis", [_case("block_nonfinite_axis", [0.9, 0.8], [0.5, 0.5], 0.5, nonfinite_axis=True)]))
    if spec["empty_cases"]:
        fixtures.append(("empty", []))
    if not fixtures:
        raise ChainError("SYNTH:NO_FIXTURES_SELECTED")
    return fixtures


def build_synth_rundir(root, spec):
    """Render fixture files under root/runs/<name>/ and return records.

    Returns (records, relpaths). Each fixture's case spec is rendered as
    strict canonical bytes (the same bytes the record embeds), so replay
    never depends on the filesystem.
    """
    fixtures = synth_fixture_set(spec)
    if not isinstance(root, str) or not root:
        raise ChainError("SYNTH:ROOT_MALFORMED")
    records = []
    relpaths = []
    for name, cases in fixtures:
        rel_cases = "runs/%s/cases.json" % name
        path_cases = os.path.join(root, rel_cases.replace("/", os.sep))
        os.makedirs(os.path.dirname(path_cases), exist_ok=True)
        with open(path_cases, "wb") as handle:
            handle.write(_strict_canon(cases))
        relpaths.append(rel_cases)
        records.append(make_record("runs/%s/receipt.json" % name, cases))
    return records, relpaths


def probe_engines():
    """MEASURE the engine's own deterministic controls c1-c10.

    Probes are measurements, not assertions of quality: each control
    reports ok honestly. Every probe is offline and in-process.
    """
    probes = []

    def measure(pid, fn):
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - probe must never crash the bundle
            ok, detail = False, "EXC:" + type(exc).__name__
        probes.append({"probe": pid, "ok": bool(ok), "detail": str(detail)})

    def _gate(axes, weights, tau):
        return lambda_v1_gate(_tensor(axes), _tensor(weights), tau)

    def _c1():
        r1 = run_report([_case("c1", [0.9, 0.8, 0.95], [0.4, 0.3, 0.3], 0.5)])
        r2 = run_report([_case("c1", [0.9, 0.8, 0.95], [0.4, 0.3, 0.3], 0.5)])
        return canonical(r1) == canonical(r2), "gate_report_deterministic"

    def _c2():
        locked = (
            SCHEMA == "szl.lambda/v1"
            and VERDICTS == (GO, "NO_GO", ABSTAIN, BLOCK)
            and all(r.advisory for r in (
                _gate([0.9], [1.0], 0.5),
                _gate([0.4], [1.0], 0.9),
                _gate([0.5], [1.0], 0.5),
                _gate([1.5], [1.0], 0.5),
            ))
        )
        return locked, "spec_surface_and_advisory_locked"

    def _c3():
        battery = [
            ([0.9], [1.0], 0.0, "LAMBDA_TAU_INVALID"),
            ([], [], 0.5, "LAMBDA_EMPTY"),
            ([0.9, 0.8], [1.0], 0.5, "LAMBDA_LENGTH_MISMATCH"),
            ([2.0, 0.5], [0.5, 0.5], 0.5, "LAMBDA_AXIS_OUT_OF_RANGE"),
            ([0.9, 0.8], [0.0, 1.0], 0.5, "LAMBDA_WEIGHT_NONPOSITIVE"),
            ([0.9, 0.8], [0.5, 0.6], 0.5, "LAMBDA_WEIGHT_SUM"),
        ]
        ok = True
        for axes, weights, tau, want in battery:
            r = _gate(axes, weights, tau)
            if r.verdict != BLOCK or r.code != want:
                ok = False
        r_raw = lambda_v1_gate([0.9], _tensor([1.0]), 0.5)
        if r_raw.verdict != BLOCK or r_raw.code != LAMBDA_TYPE_INVALID:
            ok = False
        t = _tensor([0.9, 0.8])
        t[0] = float("nan")
        r_nan = lambda_v1_gate(t, _tensor([0.5, 0.5]), 0.5)
        if r_nan.verdict != BLOCK or r_nan.code != "LAMBDA_NONFINITE_AXIS":
            ok = False
        w = _tensor([0.5, float("nan")])
        r_nanw = lambda_v1_gate(_tensor([0.9, 0.8]), w, 0.5)
        if r_nanw.verdict != BLOCK or r_nanw.code != "LAMBDA_NONFINITE_WEIGHT":
            ok = False
        return ok, "refusal_codes_verbatim_never_coerced"

    def _c4():
        r = _gate([0.9, 0.0, 0.95], [0.4, 0.3, 0.3], 0.5)
        return (
            r.verdict == "NO_GO" and r.code == "ZERO_VETO" and float(r.score) == 0.0
        ), "zero_veto_exact_zero"

    def _c5():
        r = _gate([0.5], [1.0], 0.5)
        return r.verdict == ABSTAIN and r.code == "NUMERIC_TIE", "numeric_tie_abstain"

    def _c6():
        r = _gate([0.4, 0.3], [0.5, 0.5], 0.9)
        return r.verdict == "NO_GO" and r.code == "BELOW_TAU", "below_tau_no_go"

    def _c7():
        r = _gate([0.9], [1.0], 0.5)
        return r.verdict == GO and r.code is None and 0.0 < float(r.score) <= 1.0, "go_advisory"

    def _c8():
        ok = True
        for axes, weights, tau in (
            ([1.5], [1.0], 0.5),
            ([0.9, 0.8], [0.5, 0.6], 0.5),
            ([0.9], [1.0], 0.0),
        ):
            gate = _gate(axes, weights, tau)
            try:
                lambda_v1(_tensor(axes), _tensor(weights))
                raised = None
            except LambdaV1Error as exc:
                raised = exc.code
            # tau-invalid raises in the gate path only; lambda_v1 has no tau
            if gate.verdict == BLOCK and raised is not None and raised != gate.code:
                ok = False
            if gate.verdict == BLOCK and gate.code != TAU_INVALID and raised is None:
                ok = False
        return ok, "raising_entry_agrees_with_gate_block"

    def _c9():
        obj = {"b": 2, "a": [1, 2, 3], "c": {"z": 1.5, "y": None}}
        return canonical(obj) == canonical(obj) and canonical(obj) == json.dumps(
            obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8"), "canonical_deterministic_sorted_compact"

    def _c10():
        from . import selfcheck

        report = selfcheck()
        return (
            report["all_axioms_hold"] is True
            and report["advisory"] is True
            and "Conjecture 1" in report["lambda_status"]
            and GENESIS == "0" * 64
            and len(CHAIN_KIND) > 0
            and RUN_SCHEMA == "szl.lambdagate-gate-run/v1"
            and len(ERROR_CODES) == 9
        ), "kernel_selfcheck_axioms_advisory_conjecture1"

    measure("c1_gate_report_deterministic", _c1)
    measure("c2_spec_surface_and_advisory_locked", _c2)
    measure("c3_refusal_codes_verbatim_never_coerced", _c3)
    measure("c4_zero_veto_exact_zero", _c4)
    measure("c5_numeric_tie_abstain", _c5)
    measure("c6_below_tau_no_go", _c6)
    measure("c7_go_advisory", _c7)
    measure("c8_raising_entry_agrees_with_gate_block", _c8)
    measure("c9_canonical_deterministic_sorted_compact", _c9)
    measure("c10_kernel_selfcheck_axioms_advisory_conjecture1", _c10)

    return {
        "probes": probes,
        "n_total": len(probes),
        "n_ok": sum(1 for p in probes if p["ok"]),
        "all_ok": all(p["ok"] for p in probes),
    }


def probe_machine():
    """Machine facts, number-or-UNAVAILABLE. Reported, never gating."""
    cpu = os.cpu_count()
    if isinstance(cpu, int) and cpu > 0:
        cpu_report = cpu
    else:
        cpu_report = "UNAVAILABLE"
    ram_report = "UNAVAILABLE"  # no stdlib RAM probe; honest unavailable
    return {"cpu": cpu_report, "ram": ram_report, "torch_version": torch.__version__}
