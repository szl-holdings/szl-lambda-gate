# SPDX-License-Identifier: Apache-2.0
# (c) 2026 SZL Holdings - Stephen P. Lutar - ORCID 0009-0001-0110-4173
"""Honest, falsifiable tests for szl_lambda_gate.portability (FA4/TK lane).

Every test asserts an observable contract of the module: fail-closed
structure, engine-computed reports, computed parity, verbatim refusal
codes, UNSIGNED_HONEST sealing, Conjecture-1-untouched lambda_status.
"""

import copy
import json
import os

import pytest

from szl_lambda_gate import portability as P


def _spec(**overrides):
    spec = {flag: False for flag in P.SYNTH_SPEC_FLAGS}
    spec["go_case"] = True
    spec.update(overrides)
    return spec


def _case(case_id="c1", axes=None, weights=None, tau=0.5, **kw):
    return P._case(
        case_id,
        [0.9, 0.8, 0.95] if axes is None else axes,
        [0.4, 0.3, 0.3] if weights is None else weights,
        tau,
        **kw,
    )


# ---- normalize_relpath ---------------------------------------------------- #


def test_relpath_plain_ok():
    assert P.normalize_relpath("runs/go/receipt.json") == "runs/go/receipt.json"


def test_relpath_backslash_normalized():
    assert P.normalize_relpath("runs\\go\\receipt.json") == "runs/go/receipt.json"


def test_relpath_drive_refused():
    with pytest.raises(P.ChainError, match="RELPATH_DRIVE_PREFIX_REFUSED"):
        P.normalize_relpath("C:/x/y.json")


def test_relpath_absolute_refused():
    with pytest.raises(P.ChainError, match="RELPATH_ABSOLUTE_REFUSED"):
        P.normalize_relpath("/etc/passwd")
    with pytest.raises(P.ChainError, match="RELPATH_ABSOLUTE_REFUSED"):
        P.normalize_relpath("\\\\server\\share")


def test_relpath_traversal_refused():
    with pytest.raises(P.ChainError, match="RELPATH_TRAVERSAL_REFUSED"):
        P.normalize_relpath("runs/../secrets.json")


def test_relpath_empty_and_malformed_refused():
    for bad in ("", None, 123, "runs//double.json"):
        with pytest.raises(P.ChainError, match="RELPATH_MALFORMED"):
            P.normalize_relpath(bad)


# ---- strict_load / strict canon ------------------------------------------- #


def test_strict_load_happy():
    assert P.strict_load('{"a": 1, "b": [true, null]}') == {"a": 1, "b": [True, None]}


def test_strict_load_duplicate_key_refused():
    with pytest.raises(P.ChainError, match="STRICT_LOAD_DUPLICATE_KEY"):
        P.strict_load('{"a": 1, "a": 2}')


def test_strict_load_nonfinite_refused():
    for text in ("NaN", "Infinity", "-Infinity", '{"a": NaN}'):
        with pytest.raises(P.ChainError, match="STRICT_LOAD_NONFINITE"):
            P.strict_load(text)


def test_strict_load_malformed_refused():
    for bad in ("{not json", "", None, 42, ["a"]):
        with pytest.raises(P.ChainError, match="STRICT_LOAD_MALFORMED"):
            P.strict_load(bad)


def test_strict_canon_refuses_nonfinite():
    with pytest.raises(P.ChainError, match="NONFINITE_REFUSED"):
        P._strict_canon({"x": float("nan")})
    with pytest.raises(P.ChainError, match="NONFINITE_REFUSED"):
        P._strict_canon({"x": float("inf")})


def test_strict_canon_refuses_non_json_types():
    with pytest.raises(P.ChainError, match="CANON_TYPE_REFUSED"):
        P._strict_canon({"x": object()})


def test_canonical_sorted_compact_bytes():
    raw = P.canonical({"b": 2, "a": 1})
    assert raw == b'{"a":1,"b":2}'


# ---- case validation ------------------------------------------------------- #


def test_case_validation_happy():
    checked = P._validate_cases([_case()], "T")
    assert checked[0]["case_id"] == "c1"


def test_case_missing_field_refused():
    bad = _case()
    del bad["tau"]
    with pytest.raises(P.ChainError, match="CASE_MISSING_FIELD:tau"):
        P._validate_cases([bad], "T")


def test_case_duplicate_id_refused():
    with pytest.raises(P.ChainError, match="DUPLICATE_CASE_ID"):
        P._validate_cases([_case("dup"), _case("dup")], "T")


def test_case_non_bool_flag_refused():
    bad = _case()
    bad["axes_raw"] = "yes"
    with pytest.raises(P.ChainError, match="FLAG_NOT_BOOL"):
        P._validate_cases([bad], "T")


def test_case_non_number_refused():
    bad = _case()
    bad["axes"] = [0.9, "0.8"]
    with pytest.raises(P.ChainError, match="NUMBER_MALFORMED"):
        P._validate_cases([bad], "T")
    bad2 = _case()
    bad2["tau"] = True
    with pytest.raises(P.ChainError, match="TAU_MALFORMED"):
        P._validate_cases([bad2], "T")


def test_case_nonfinite_spec_refused_at_boundary():
    bad = _case()
    bad["axes"] = [0.9, float("nan")]
    with pytest.raises(P.ChainError, match="CASES_NONFINITE_REFUSED"):
        P._validate_cases([bad], "T")


def test_cases_not_list_refused():
    with pytest.raises(P.ChainError, match="CASES_MALFORMED"):
        P._validate_cases({"not": "a list"}, "T")


# ---- run_report / make_record: the engine RUNS ----------------------------- #


def test_run_report_go_case():
    rep = P.run_report([_case("go", tau=0.5)])
    assert rep["schema"] == P.RUN_SCHEMA
    assert rep["engine"] == "szl.lambda/v1"
    entry = rep["results"]["go"]
    assert entry["state"] == "MEASURED"
    assert entry["verdict"] == "GO"
    assert entry["code"] is None
    assert entry["advisory"] is True
    assert 0.0 < entry["score"] <= 1.0
    assert entry["score_hex"] == entry["score"].hex()
    assert entry["lambda_v1_error_code"] is None


def test_run_report_zero_veto_recorded_verbatim():
    rep = P.run_report([_case("zv", axes=[0.9, 0.0, 0.95])])
    entry = rep["results"]["zv"]
    assert entry["verdict"] == "NO_GO"
    assert entry["code"] == "ZERO_VETO"
    assert entry["score"] == 0.0


def test_run_report_below_tau():
    rep = P.run_report([_case("bt", axes=[0.4, 0.3], weights=[0.5, 0.5], tau=0.9)])
    assert rep["results"]["bt"]["verdict"] == "NO_GO"
    assert rep["results"]["bt"]["code"] == "BELOW_TAU"


def test_run_report_numeric_tie_abstain():
    rep = P.run_report([_case("nt", axes=[0.5], weights=[1.0], tau=0.5)])
    assert rep["results"]["nt"]["verdict"] == "ABSTAIN"
    assert rep["results"]["nt"]["code"] == "NUMERIC_TIE"


def test_run_report_block_codes_verbatim():
    cases = [
        _case("b_tau", tau=0.0),
        _case("b_empty", axes=[], weights=[]),
        _case("b_len", axes=[0.9, 0.8, 0.7], weights=[0.5, 0.5]),
        _case("b_range", axes=[1.5, 0.5], weights=[0.5, 0.5]),
        _case("b_wsum", axes=[0.9, 0.8], weights=[0.5, 0.6]),
        _case("b_wpos", axes=[0.9, 0.8], weights=[0.0, 1.0]),
        _case("b_raw", axes_raw=True),
        _case("b_nan", nonfinite_axis=True),
    ]
    rep = P.run_report(cases)
    expected = {
        "b_tau": "LAMBDA_TAU_INVALID",
        "b_empty": "LAMBDA_EMPTY",
        "b_len": "LAMBDA_LENGTH_MISMATCH",
        "b_range": "LAMBDA_AXIS_OUT_OF_RANGE",
        "b_wsum": "LAMBDA_WEIGHT_SUM",
        "b_wpos": "LAMBDA_WEIGHT_NONPOSITIVE",
        "b_raw": "LAMBDA_TYPE_INVALID",
        "b_nan": "LAMBDA_NONFINITE_AXIS",
    }
    for cid, code in expected.items():
        entry = rep["results"][cid]
        assert entry["verdict"] == "BLOCK", cid
        assert entry["code"] == code, cid
        assert entry["score"] is None, cid
        assert entry["lambda_v1_error_code"] == (None if code == "LAMBDA_TAU_INVALID" else code), cid


def test_run_report_empty_cases_honest_zero_run():
    rep = P.run_report([])
    assert rep["state"] == "MEASURED"
    assert rep["results"] == {}


def test_make_record_runs_engine_no_report_parameter():
    rec = P.make_record("runs/x/receipt.json", [_case("go")])
    assert rec["relpath"] == "runs/x/receipt.json"
    assert rec["recorded_report"]["results"]["go"]["verdict"] == "GO"
    with pytest.raises(TypeError):
        P.make_record("runs/x/receipt.json", [_case("go")], {"fake": "report"})


def test_record_id_deterministic():
    r1 = P.make_record("runs/a/receipt.json", [_case("go")])
    r2 = P.make_record("runs/a/receipt.json", [_case("go")])
    assert P.record_id(r1) == P.record_id(r2)
    assert len(P.record_id(r1)) == 64


def test_replay_record_computes_parity():
    rec = P.make_record("runs/a/receipt.json", [_case("go"), _case("b_tau", tau=0.0)])
    outcome = P.replay_record(rec)
    assert outcome["parity"] is True


def test_replay_parity_fail_on_tampered_report():
    rec = P.make_record("runs/a/receipt.json", [_case("go")])
    tampered = copy.deepcopy(rec)
    tampered["recorded_report"]["results"]["go"]["verdict"] = "BLOCK"  # manufactured
    outcome = P.replay_record(tampered)
    assert outcome["parity"] is False


# ---- chain ----------------------------------------------------------------- #


def test_build_chain_shape_and_self_hash():
    records = [P.make_record("runs/a/receipt.json", [_case("go")]),
               P.make_record("runs/b/receipt.json", [_case("b_tau", tau=0.0)])]
    chain = P.build_chain(records, _spec())
    assert chain["kind"] == P.CHAIN_KIND
    assert chain["prev"] == P.GENESIS
    assert chain["signature"] == P.UNSIGNED_HONEST
    assert chain["production_admission"] == "NOT_EVALUATED"
    assert "Conjecture 1" in chain["lambda_status"]
    blanked = dict(chain)
    blanked["self_hash"] = ""
    assert chain["self_hash"] == P._sha256_hex(P._strict_canon(blanked))


def test_build_chain_no_records_refused():
    with pytest.raises(P.ChainError, match="NO_RECORDS"):
        P.build_chain([], _spec())


def test_build_chain_duplicate_relpath_refused():
    rec = P.make_record("runs/a/receipt.json", [_case("go")])
    with pytest.raises(P.ChainError, match="DUPLICATE_RELPATH"):
        P.build_chain([rec, rec], _spec())


def test_build_chain_prev_malformed_refused():
    rec = P.make_record("runs/a/receipt.json", [_case("go")])
    with pytest.raises(P.ChainError, match="PREV_MALFORMED"):
        P.build_chain([rec], _spec(), prev="xyz")


def test_spec_validation_unknown_and_missing_flags():
    full = {flag: True for flag in P.SYNTH_SPEC_FLAGS}
    full["bogus"] = True
    with pytest.raises(P.ChainError, match="SPEC_UNKNOWN_FLAG"):
        P.build_chain([P.make_record("r.json", [_case("go")])], full)
    with pytest.raises(P.ChainError, match="SPEC_MISSING_FLAG"):
        P.build_chain([P.make_record("r.json", [_case("go")])], {"go_case": True})


def test_nan_chain_can_never_be_resealed():
    rec = P.make_record("runs/a/receipt.json", [_case("go")])
    chain = P.build_chain([rec], _spec())
    chain["records"][0]["cases"][0]["axes"].append(float("nan"))
    with pytest.raises(P.ChainError, match="NONFINITE_REFUSED"):
        P._strict_canon(chain)


# ---- verify_receipts -------------------------------------------------------- #


def _verified_chain():
    records = [
        P.make_record("runs/go/receipt.json", [_case("go")]),
        P.make_record("runs/block/receipt.json", [_case("b_tau", tau=0.0)]),
        P.make_record("runs/empty/receipt.json", []),
    ]
    return P.build_chain(records, _spec())


def test_verify_receipts_happy_verified():
    chain = _verified_chain()
    verdict = P.verify_receipts(chain)
    assert verdict["decision"] == "VERIFIED"
    assert verdict["fail_reasons"] == []
    assert verdict["n_audited"] == 3
    assert verdict["parity_pass"] == 3
    assert verdict["production_admission"] == "NOT_EVALUATED"
    assert verdict["wall_ms"] is not None  # reported, never gating


def test_verify_kind_mismatch_raises():
    chain = _verified_chain()
    chain["kind"] = "other/chain/v1"
    with pytest.raises(P.ChainError, match="KIND_MISMATCH"):
        P.verify_receipts(chain)


def test_verify_forged_signature_rejected():
    chain = _verified_chain()
    chain["signature"] = "SIGNED_FAKE"
    verdict = P.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert "SIGNATURE_NOT_UNSIGNED_HONEST" in verdict["fail_reasons"]


def test_verify_self_hash_tamper_rejected():
    chain = _verified_chain()
    chain["records"][0]["recorded_report"]["results"]["go"]["verdict"] = "BLOCK"
    verdict = P.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("SELF_HASH_MISMATCH" in r for r in verdict["fail_reasons"])
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_input_hash_tamper_rejected_without_reseal():
    chain = _verified_chain()
    # tamper a record but keep the chain self_hash consistent by recomputing it
    chain["records"][0]["cases"][0]["tau"] = 0.9
    blanked = dict(chain)
    blanked["self_hash"] = ""
    chain["self_hash"] = P._sha256_hex(P._strict_canon(blanked))
    verdict = P.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_HASH_MISMATCH" in r for r in verdict["fail_reasons"])


def test_verify_parity_fail_rejected():
    chain = _verified_chain()
    # forge a report the engine would never produce, then reseal self_hash AND inputs
    rec = chain["records"][0]
    rec["recorded_report"]["results"]["go"]["verdict"] = "ABSTAIN"
    rec["recorded_report"]["results"]["go"]["code"] = "NUMERIC_TIE"
    chain["inputs"][rec["relpath"]] = P._sha256_hex(P._strict_canon(rec))
    blanked = dict(chain)
    blanked["self_hash"] = ""
    chain["self_hash"] = P._sha256_hex(P._strict_canon(blanked))
    verdict = P.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("PARITY_FAIL" in r for r in verdict["fail_reasons"])


def test_verify_duplicate_relpath_rejected():
    rec = P.make_record("runs/a/receipt.json", [_case("go")])
    chain = P.build_chain([rec], _spec())
    chain["records"].append(copy.deepcopy(rec))
    verdict = P.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("DUPLICATE_RELPATH" in r for r in verdict["fail_reasons"])


def test_verify_orphan_input_rejected():
    chain = _verified_chain()
    chain["inputs"]["runs/ghost/receipt.json"] = "0" * 64
    verdict = P.verify_receipts(chain)
    assert verdict["decision"] == "REJECTED"
    assert any("INPUT_ORPHAN" in r for r in verdict["fail_reasons"])


def test_verify_malformed_chain_raises():
    with pytest.raises(P.ChainError, match="CHAIN_MALFORMED"):
        P.verify_receipts("not a chain")


# ---- synth fixtures / rundir ------------------------------------------------ #


def test_synth_fixture_set_all_flags():
    spec = {flag: True for flag in P.SYNTH_SPEC_FLAGS}
    fixtures = P.synth_fixture_set(spec)
    names = [name for name, _ in fixtures]
    assert names == [
        "go", "zero_veto", "below_tau", "numeric_tie", "block_tau_invalid",
        "block_axis_out_of_range", "block_weight_sum", "block_length_mismatch",
        "block_type_invalid", "block_nonfinite_axis", "empty",
    ]


def test_synth_no_fixtures_refused():
    with pytest.raises(P.ChainError, match="NO_FIXTURES_SELECTED"):
        P.synth_fixture_set({flag: False for flag in P.SYNTH_SPEC_FLAGS})


def test_build_synth_rundir_writes_and_records(tmp_path):
    spec = _spec(zero_veto=True, block_tau_invalid=True, empty_cases=True)
    records, relpaths = P.build_synth_rundir(str(tmp_path), spec)
    assert len(records) == 4
    for rel in relpaths:
        assert (tmp_path / rel.replace("/", os.sep)).exists()
    chain = P.build_chain(records, spec)
    assert P.verify_receipts(chain)["decision"] == "VERIFIED"


def test_build_synth_rundir_bad_root_refused():
    with pytest.raises(P.ChainError, match="ROOT_MALFORMED"):
        P.build_synth_rundir("", _spec())


# ---- probes ------------------------------------------------------------------ #


def test_probe_engines_all_ok_ten_controls():
    report = P.probe_engines()
    assert report["n_total"] == 10
    assert report["n_ok"] == 10
    assert report["all_ok"] is True
    assert [p["probe"] for p in report["probes"]] == [
        "c1_gate_report_deterministic",
        "c2_spec_surface_and_advisory_locked",
        "c3_refusal_codes_verbatim_never_coerced",
        "c4_zero_veto_exact_zero",
        "c5_numeric_tie_abstain",
        "c6_below_tau_no_go",
        "c7_go_advisory",
        "c8_raising_entry_agrees_with_gate_block",
        "c9_canonical_deterministic_sorted_compact",
        "c10_kernel_selfcheck_axioms_advisory_conjecture1",
    ]


def test_probe_machine_number_or_unavailable():
    m = P.probe_machine()
    assert isinstance(m["cpu"], int) and m["cpu"] > 0 or m["cpu"] == "UNAVAILABLE"
    assert m["ram"] == "UNAVAILABLE"
    assert isinstance(m["torch_version"], str) and m["torch_version"]


# ---- honesty constants -------------------------------------------------------- #


def test_unsigned_honest_and_admission_constants():
    assert P.UNSIGNED_HONEST.startswith("UNSIGNED_HONEST")
    assert P.PRODUCTION_ADMISSION == "NOT_EVALUATED"
    assert P.GENESIS == "0" * 64
    assert "Conjecture 1" in P.LAMBDA_STATUS


def test_chain_roundtrip_through_strict_load():
    chain = _verified_chain()
    text = P.canonical(chain).decode("utf-8")
    loaded = P.strict_load(text)
    assert loaded == chain
    assert P.verify_receipts(loaded)["decision"] == "VERIFIED"


def test_record_json_serializable_strict():
    rec = P.make_record("runs/a/receipt.json", [_case("go"), _case("b_nan", nonfinite_axis=True)])
    blob = json.dumps(rec, allow_nan=False, sort_keys=True, separators=(",", ":"))
    assert json.loads(blob)["relpath"] == "runs/a/receipt.json"
