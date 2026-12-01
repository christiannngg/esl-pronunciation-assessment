"""Independent audit of results/final (US 10.x).

Deliberately shares NO code with report_final*.py: standard library only. It
re-derives numbers from the raw CSV rows and compares them with what the
registry (results/final/numbers.json) and the final tables say.

    python -m src.evaluation.audit_numbers            # prints a report, exit 1 on any FAIL
    python -m src.evaluation.audit_numbers --out docs/numbers_audit.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FAILS: list[str] = []
NOTES: list[str] = []
COUNTS: dict[str, int] = {}


def rows(rel):
    with open(REPO / rel, newline="") as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def check(name, ok, detail=""):
    COUNTS[name] = COUNTS.get(name, 0) + 1
    if not ok:
        FAILS.append(f"[{name}] {detail}")


# 1. registry: re-read every number from its source -------------------------------------------
def audit_registry():
    reg = json.load(open(REPO / "results/final/numbers.json"))["numbers"]
    keys = [r["key"] for r in reg]
    check("registry.unique_keys", len(keys) == len(set(keys)), "duplicate keys")
    # completeness: the registry must contain every group the documents quote (a stale registry would otherwise audit cleanly)
    for prefix, n_expected in (("planted.", 4), ("guard.", 12), ("heldout.", 24), ("parity.", 21), ("align.", 7), ("case.", 34), ("ext.", 132), ("s11.", 62)):
        n_found = sum(k.startswith(prefix) for k in keys)
        check("registry.groups_complete", n_found == n_expected, f"{prefix}* has {n_found} entries, expected {n_expected}")
    cache = {}
    for r in reg:
        src = REPO / r["source"]
        if "evidence" in r:  # prose-only number: evidence must be in the file and contain the value
            text = cache.setdefault(r["source"], src.read_text())
            norm = lambda s: re.sub(r"\s+", " ", s)
            check("registry.prose_evidence_present", norm(r["evidence"]) in norm(text),
                  f'{r["key"]}: evidence not found in {r["source"]}')
            digits = re.findall(r"[-+−]?\d+(?:\.\d+)?", r["evidence"].replace("−", "-"))
            vals = {abs(float(d)) for d in digits}
            check("registry.prose_value_in_evidence",
                  any(abs(abs(r["value"]) - v) < 1e-9 for v in vals) or
                  any(abs(abs(r["value"]) - v / 100) < 1e-9 for v in vals),
                  f'{r["key"]}: value {r["value"]} not among numbers of evidence {r["evidence"]!r}')
            continue
        data = cache.setdefault(r["source"], rows(r["source"]))
        first = next(iter(data[0])) if data else None  # pandas wrote the index with an empty header

        def cell(d, k):
            return d.get(first) if k == "Unnamed: 0" else d.get(k)

        hit = [d for d in data if all(str(cell(d, k)) == str(v) for k, v in r["where"].items())]
        check("registry.unique_row", len(hit) == 1, f'{r["key"]}: {len(hit)} rows match {r["where"]}')
        if len(hit) != 1:
            continue
        raw = fl(hit[0][r["column"]])
        check("registry.value_matches_source",
              abs(round(raw, r["precision"]) - r["value"]) < 10 ** -(r["precision"] + 1),
              f'{r["key"]}: source {raw} -> {round(raw, r["precision"])} but registry {r["value"]}')
    return len(reg)


# 2. internal consistency of the result tables ------------------------------------------------
def audit_consistency():
    for rel, est in (("results/tables/midterm/us71_systems.csv", "test"),
                     ("results/final/tables/t1_ladder.csv", "test")):
        for d in rows(rel):
            lo, hi, v = fl(d.get("lo")), fl(d.get("hi")), fl(d[est])
            if not math.isnan(lo) and not math.isnan(hi):
                check("ci.point_inside_interval", lo - 1e-9 <= v <= hi + 1e-9,
                      f"{rel} {d['task']}/{d['system']}: {lo:.3f} {v:.3f} {hi:.3f}")

    ladder = {(d["task"], d["system"]): fl(d["test"]) for d in rows("results/final/tables/t1_ladder.csv")}
    for d in rows("results/final/tables/t2_headline.csv"):
        lo, hi, delta = fl(d["lo"]), fl(d["hi"]), fl(d["delta"])
        check("t2.delta_inside_ci", lo <= delta <= hi, f"{d['family']}/{d['task']}: {lo} {delta} {hi}")
        check("t2.ci_excludes_zero_flag", (d["ci_excludes_zero"] == "True") == (lo > 0 or hi < 0),
              f"{d['task']} {d['a']}->{d['b']}")
        p = fl(d["p_raw"])
        check("t2.p_resolution", abs(p * 500 - round(p * 500)) < 1e-6, f"{d['task']} p_raw {p}")
        check("t2.p_floor", abs(fl(d["p_floored"]) - max(p, 1 / 500)) < 1e-9, f"{d['task']} floor")
        a = ladder.get((d["task"], d["a"]))
        if a:
            lower_better = next(x["metric"] for x in rows("results/final/tables/t1_ladder.csv")
                                if x["task"] == d["task"]) == "rmse"
            pct = (-delta if lower_better else delta) / a * 100
            check("t2.improvement_pct", abs(pct - fl(d["improvement_pct"])) < 1e-6,
                  f"{d['task']}: recomputed {pct:.4f} vs {d['improvement_pct']}")
    # Holm, recomputed per family from p_floored
    fam = {}
    for d in rows("results/final/tables/t2_headline.csv"):
        fam.setdefault(d["family"], []).append(d)
    for f, ds in fam.items():
        m = len(ds)
        order = sorted(range(m), key=lambda i: fl(ds[i]["p_floored"]))
        run, adj = 0.0, {}
        for rank, i in enumerate(order):
            run = max(run, (m - rank) * fl(ds[i]["p_floored"]))
            adj[i] = min(1.0, run)
        for i, d in enumerate(ds):
            check("t2.holm_recomputed", abs(adj[i] - fl(d["p_holm"])) < 1e-9,
                  f"{f}/{d['task']}: recomputed {adj[i]:.4f} vs {d['p_holm']}")
            check("t2.holm_flag", (fl(d["p_holm"]) < 0.05) == (d["holm_significant"] == "True"),
                  f"{f}/{d['task']}")
        NOTES.append(f"Holm family {f}: m = {m}")


# 3. Check 1 (held-out replay) recomputed from raw rows ---------------------------------------
def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def audit_heldout():
    summ = {d["statistic"]: fl(d["value"]) for d in rows("results/tables/serving/heldout_replay_summary.csv")}
    rep = [d for d in rows("results/tables/serving/heldout_replay.csv") if d["http_status"] == "200"]
    sel = rows("results/tables/serving/heldout_selection.csv")
    check("heldout.n_recordings", len(rep) == summ["recordings"] == summ["scored"] == 12, f"{len(rep)}")
    check("heldout.all_test_split", all(d["split"] == "test" for d in rep), "non-test utterance in replay")
    check("heldout.selection_matches", {d["utt_id"] for d in rep} <= {d["utt_id"] for d in sel},
          "replayed utterance not in committed selection")
    for tag in ("accuracy", "fluency", "prosodic", "total"):
        m = [fl(d[f"model_{tag}"]) for d in rep]
        e = [fl(d[f"expert_{tag}"]) for d in rep]
        mae = sum(abs(a - b) for a, b in zip(m, e)) / len(m)
        bias = sum(a - b for a, b in zip(m, e)) / len(m)
        r = pearson(m, e)
        for nm, v in ((f"sentence_{tag}_mae", mae), (f"sentence_{tag}_bias", bias), (f"sentence_{tag}_pearson", r)):
            check("heldout.sentence_stats", abs(v - summ[nm]) < 1e-6, f"{nm}: {v:.6f} vs {summ[nm]:.6f}")
    # word level: one row per (utt, word) from the phone-level file
    wd = {}
    for d in rows("results/tables/serving/heldout_replay_words.csv"):
        wd[(d["utt_id"], d["word_idx"])] = (fl(d["model_word_accuracy"]), fl(d["expert_word_accuracy"]))
    m, e = zip(*wd.values())
    check("heldout.n_words", len(wd) == summ["words"], f"{len(wd)} vs {summ['words']}")
    mae = sum(abs(a - b) for a, b in zip(m, e)) / len(m)
    check("heldout.word_mae", abs(mae - summ["word_accuracy_mae"]) < 1e-6, f"{mae} vs {summ['word_accuracy_mae']}")
    check("heldout.word_pearson", abs(pearson(m, e) - summ["word_accuracy_pearson"]) < 1e-6, "word pearson")
    low = [(a, b) for a, b in wd.values() if b < 7]
    NOTES.append(f"Check 1 words with expert accuracy < 7: n = {len(low)}, min model score among them = "
                 f"{min(a for a, _ in low):.2f}" if low else "Check 1: no expert word below 7")
    # phone level
    ph = rows("results/tables/serving/heldout_replay_words.csv")
    check("heldout.n_phones", len(ph) == summ["phones"], f"{len(ph)} vs {summ['phones']}")
    flagged = [d for d in ph if d["flagged"] == "True"]
    check("heldout.flagged", len(flagged) == summ["flagged_phones"], f"{len(flagged)} vs {summ['flagged_phones']}")
    # the expert-error threshold is not stored in the summary: find the one that reproduces 13
    cands = [t for t in (0.5, 1.0, 1.5) if sum(fl(d["expert_phone_score"]) < t for d in ph) == summ["expert_mispronounced_phones"]]
    check("heldout.expert_error_threshold_exists", bool(cands), "no threshold in {0.5, 1.0, 1.5} reproduces 13 expert errors")
    if cands:
        t = cands[0]
        NOTES.append(f"Check 1 expert-error threshold reproducing 13: expert_phone_score < {t}")
        err = [fl(d["expert_phone_score"]) < t for d in ph]
        fg = [d["flagged"] == "True" for d in ph]
        tp = sum(a and b for a, b in zip(err, fg))
        fp = sum((not a) and b for a, b in zip(err, fg))
        fn = sum(a and (not b) for a, b in zip(err, fg))
        for nm, v in (("flag_true_positive", tp), ("flag_false_positive", fp), ("flag_false_negative", fn)):
            check("heldout.flag_confusion", v == summ[nm], f"{nm}: {v} vs {summ[nm]}")


# 4. Check 2 (planted errors) recomputed from raw reads ---------------------------------------
def audit_planted():
    rd = rows("results/tables/serving/planted_results.csv")
    summ = {d["sub"]: d for d in rows("results/tables/serving/planted_summary.csv")}
    check("planted.n_reads", len(rd) == 36 and sum(d["condition"] == "planted" for d in rd) == 18, f"{len(rd)} reads")
    check("planted.no_guard_warning", not any("poor_sentence_fit" in d.get("warnings", "") for d in rd), "a planted-check read carries poor_sentence_fit")
    check("planted.all_http_200", all(d["http_status"] == "200" for d in rd), "non-200 read")
    for sub in sorted(s for s in summ if s != "all"):
        for cond in ("normal", "planted"):
            acc = [round(fl(d["target_word_accuracy"]), 1) for d in rd if d["sub"] == sub and d["condition"] == cond]
            got = [fl(x) for x in summ[sub][f"{cond}_target_word_accuracy"].split()]
            check("planted.accuracy_lists", sorted(acc) == sorted(got), f"{sub}/{cond}: {acc} vs {got}")
            fg = sum(d["target_phone_flagged"] == "True" for d in rd if d["sub"] == sub and d["condition"] == cond)
            check("planted.flag_counts", fg == int(float(summ[sub][f"{cond}_target_phone_flagged"])), f"{sub}/{cond}")
    for cond in ("normal", "planted"):
        n = sum(d["condition"] == cond for d in rd)
        check("planted.totals", n == int(float(summ["all"][f"{cond}_reads"])), cond)
    # per-substitution mean change, and the strict rule (every planted < every normal)
    out = []
    for sub in sorted(s for s in summ if s != "all"):
        nrm = [fl(d["target_word_accuracy"]) for d in rd if d["sub"] == sub and d["condition"] == "normal"]
        pl = [fl(d["target_word_accuracy"]) for d in rd if d["sub"] == sub and d["condition"] == "planted"]
        strict = max(pl) < min(nrm)
        out.append(f"{sub} {summ[sub]['target_word']}: mean change {sum(pl)/3 - sum(nrm)/3:+.2f}, strict rule {'pass' if strict else 'no'}")
    NOTES.extend(["Check 2 recomputed: " + o for o in out])
    ctrl_n = sum(fl(d["control_word_accuracy_mean"]) for d in rd if d["condition"] == "normal") / 18
    ctrl_p = sum(fl(d["control_word_accuracy_mean"]) for d in rd if d["condition"] == "planted") / 18
    NOTES.append(f"Check 2 control-word accuracy: normal {ctrl_n:.2f}, planted {ctrl_p:.2f}")


# 4b. sentence-fit guard recomputed from the per-alignment features --------------------------------
def audit_guard():
    code = (REPO / "src/serving/guard.py").read_text()
    m = re.search(r'Rule\("min_phone_frac", "high", ([0-9.]+)\)', code)
    check("guard.rule_in_code", m is not None, "frozen rule not found in guard.py")
    if not m:
        return
    thr = float(m.group(1))
    for tag, feats, summ in (("cal", "mismatch_features.csv", "mismatch_summary.csv"), ("val", "mismatch_validate_features.csv", "mismatch_validate_summary.csv")):
        data = rows(f"results/tables/serving/{feats}")
        s = rows(f"results/tables/serving/{summ}")
        for kind in ("matched", "mismatched"):
            al = [d for d in data if d["kind"] == kind and d["status"] == "aligned"]
            flagged = sum(fl(d["min_phone_frac"]) >= thr for d in al)
            if tag == "val":
                row = next(d for d in s if d["kind"] == kind)
                check("guard.val_counts", (len(al), flagged) == (int(float(row["aligned"])), int(float(row["flagged_by_guard"]))), f"{kind}: {len(al)}/{flagged} vs {row}")
            else:
                row = next(d for d in s if d["feature"] == "min_phone_frac")
                # the calibration threshold is the matched 95th percentile (0.217391); the frozen rule 0.2173 must flag the same clips
                check("guard.cal_rate", abs(flagged / len(al) - fl(row[f"{kind}_flagged"])) < 1e-9, f"{kind}: {flagged}/{len(al)} vs {row[f'{kind}_flagged']}")
        check("guard.no_overlap", not ({d["utt_id"] for d in rows("results/tables/serving/mismatch_features.csv")} & {d["utt_id"] for d in rows("results/tables/serving/mismatch_validate_features.csv")}),
              "a clip is in both the calibration and the validation set")
    hr = rows("results/tables/serving/heldout_replay.csv")
    NOTES.append("Guard on the 12 held-out clips: " + ", ".join(f"{d['prompt_id']} ({d['expert_total']})" for d in hr if "poor_sentence_fit" in d["warnings"]) + " flagged (expert total in brackets).")


# 6. external benchmark (US 11.1): provenance of the published values, and every comparison re-derived from raw rows -------
def audit_external():
    pub = rows("results/tables/external/gopt_published.csv")
    cmp = rows("results/final/tables/t7_external_compare.csv")
    ext = rows("results/final/tables/t7_external.csv")
    slices = rows("results/tables/generalization/us81_slices.csv")
    ladder = rows("results/final/tables/t1_ladder.csv")
    for p in pub:
        label = f'{p["label"]}/{p["metric"]}'
        check("external.provenance", all(p[k].strip() for k in ("paper", "table", "verified_on", "verbatim_row")), f"{label}: missing provenance")
        check("external.acoustic_model", p["acoustic_model"] == "Librispeech", f"{label}: only the public-acoustic-model row is comparable")
        for col in ("mean", "sd"):  # the number must be one that is printed in the row it was transcribed from
            check("external.value_in_verbatim_row", f"{fl(p[col]):.3f}" in p["verbatim_row"], f"{label}: {col} {p[col]} not in the verbatim row")

    def ref_verdict(lo, hi, ref, higher):  # written independently of report_external.verdict
        if ref < lo:
            return "ours_better" if higher else "ref_better"
        if ref > hi:
            return "ref_better" if higher else "ours_better"
        return "not_distinguishable"

    for c in cmp:
        t = c["task"]
        higher = c["better"] == "higher"
        g = [p for p in pub if p["compared_to"] == t.replace("_mse", "") and p["metric"] == c["metric"]]
        check("external.one_published_row", len(g) == 1, f"{t}: {len(g)} published rows")
        if len(g) != 1:
            continue
        g = g[0]
        check("external.gopt_value", abs(fl(c["gopt"]) - fl(g["mean"])) < 1e-9 and abs(fl(c["gopt_sd"]) - fl(g["sd"])) < 1e-9, f"{t}: gopt differs from the published file")
        if c["metric"] == "pcc":
            s = [r for r in slices if r["task"] == t and r["system"] == "MT-GN15" and r["family"] == "all" and r["group"] == "all" and r["metric"] == "pcc"]
            check("external.our_pcc_source_row", len(s) == 1, f"{t}: {len(s)} rows in us81_slices.csv")
            if len(s) == 1:
                s = s[0]
                check("external.ours_matches_slices", all(abs(fl(c[a]) - fl(s[b])) < 1e-9 for a, b in (("ours", "value"), ("ours_lo", "lo"), ("ours_hi", "hi"))),
                      f"{t}: ours differs from us81_slices.csv")
                check("external.same_test_items", int(fl(c["n_items_ours"])) == int(fl(s["n_rows"])) == int(fl(g["test_items"])),
                      f"{t}: our {s['n_rows']} items vs published {g['test_items']}")
        else:  # phone-score MSE = RMSE squared, interval ends squared
            r = [x for x in ladder if x["task"] == "phone_score" and x["system"] == "MT-GN15"]
            check("external.mse_from_rmse", len(r) == 1 and all(abs(fl(c[a]) - fl(r[0][b]) ** 2) < 1e-9 for a, b in (("ours", "test"), ("ours_lo", "lo"), ("ours_hi", "hi"))),
                  f"{t}: not the square of the RMSE row")
        check("external.diff", abs(fl(c["diff"]) - (fl(c["ours"]) - fl(c["gopt"]))) < 1e-9, f"{t}: diff is not ours - gopt")
        check("external.verdict", c["verdict"] == ref_verdict(fl(c["ours_lo"]), fl(c["ours_hi"]), fl(c["gopt"]), higher), f"{t}: verdict {c['verdict']} contradicts the rule")
        check("external.same_test_set_flag", c["same_test_set"] == "True", f"{t}: tests differ")
    for e in ext:  # the ladder rows are the stored PCCs; the GOPT rows are the published mean +/- 1 SD
        if e["system"].startswith("GOPT"):
            g = [p for p in pub if p["compared_to"] == e["task"] and p["metric"] == "pcc"][0]
            check("external.gopt_interval", abs(fl(e["value"]) - fl(g["mean"])) < 1e-9 and abs(fl(e["hi"]) - fl(e["lo"]) - 2 * fl(g["sd"])) < 1e-9, f'{e["task"]}: GOPT interval')
        else:
            s = [r for r in slices if r["task"] == e["task"] and r["system"] == e["system"] and r["family"] == "all" and r["group"] == "all" and r["metric"] == "pcc"]
            check("external.ladder_matches_slices", len(s) == 1 and all(abs(fl(e[a]) - fl(s[0][b])) < 1e-9 for a, b in (("value", "value"), ("lo", "lo"), ("hi", "hi"))),
                  f'{e["task"]} {e["system"]}: differs from us81_slices.csv')


# 5. numbers typed by hand in prose documents must be traceable -------------------------------
DEC = re.compile(r"(?<![\w.])[-+−]?\d+\.\d+(?![\w.])")


def audit_docs(paths):
    reg = json.load(open(REPO / "results/final/numbers.json"))["numbers"]
    known = set()
    for r in reg:
        for p in (1, 2, 3):
            known.add(f"{abs(r['value']):.{p}f}")
    # raw CSV values too, because us92 quotes per-read accuracies etc.
    for rel in ("results/tables/serving/planted_results.csv", "results/tables/serving/heldout_replay.csv",
                "results/tables/serving/heldout_failure_example.csv",
                "results/tables/serving/mismatch_summary.csv", "results/tables/serving/mismatch_validate_summary.csv",
                "results/tables/serving/heldout_failure_example_words.csv"):
        p = REPO / rel
        if p.exists():
            for d in rows(rel):
                for v in d.values():
                    x = fl(v)
                    if not math.isnan(x):
                        for k in (1, 2, 3):
                            known.add(f"{abs(x):.{k}f}")
    for rel in paths:
        p = REPO / rel
        if not p.exists():
            NOTES.append(f"doc scan skipped (file not found): {rel}")
            continue
        text = re.sub(r"```.*?```", "", p.read_text(), flags=re.S)
        text = re.sub(r"https?://\S+", "", text)                                     # URLs (arXiv ids look like decimals)
        text = re.sub(r"US\s+\d+\.\d+(?:(?:,|\s+and)\s*\d+\.\d+)*", "US", text)   # user-story ids, not results
        text = text.replace("wav2vec 2.0", "wav2vec")
        text = re.sub(r"(?im)^#+\s+\d+(?:\.\d+)*.*$", "", text)                       # numbered headings
        text = re.sub(r"(?i)\b(?:section|sections|§)\s*\d+\.\d+", "section", text)  # cross-references
        loose = []
        for m in DEC.finditer(text):
            tok = m.group(0).lstrip("+-−")
            if tok in known or re.fullmatch(r"v?\d\.\d", tok) and False:
                COUNTS["docs.traceable_decimals"] = COUNTS.get("docs.traceable_decimals", 0) + 1
            else:
                loose.append((text.count("\n", 0, m.start()) + 1, tok))
        if loose:
            NOTES.append(f"{rel}: {len(loose)} decimals not traceable to the registry or raw CSVs (manual review): "
                         + ", ".join(f"{t}@L{ln}" for ln, t in loose[:40]) + (" ..." if len(loose) > 40 else ""))
        else:
            NOTES.append(f"{rel}: every decimal traceable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--docs", nargs="*", default=["docs/weakness_fix_casebook.md", "docs/us92_no_participants.md", "README.md", "docs/model_card.md"])
    a = ap.parse_args()
    n = audit_registry()
    audit_consistency()
    audit_heldout()
    audit_planted()
    audit_guard()
    audit_external()
    audit_docs(a.docs)
    NOTES.append("Manual review of the 4 remaining us92 decimals (2026-11-27): 2.7 = model total 5.7135 minus expert 3 for h12 "
                 "(heldout_replay.csv); 6.1 = the 6.13 minimum above, rounded; 3.1 = a section cross-reference. "
                 "Failure-example word scores 9.2, 9.9, 8.5, 9.2, 5.2 match heldout_failure_example_words.csv. "
                 "README 3.10 is the Python version; model_card 6.1 is the same 6.13 minimum. "
                 "docs/methodology.md and docs/REPRODUCE.md are not scanned: they hold configuration values (learning rates, epochs) and no results.")
    lines = ["# Independent numbers audit", "",
             f"Registry entries re-read from source: {n}. Checks run: {sum(COUNTS.values())}. "
             f"Failures: {len(FAILS)}.", "", "## Checks by kind", ""]
    lines += [f"- `{k}`: {v}" for k, v in sorted(COUNTS.items())]
    lines += ["", "## Failures", ""] + ([f"- {f}" for f in FAILS] or ["- none"])
    lines += ["", "## Notes for manual review", ""] + [f"- {x}" for x in NOTES]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        (REPO / a.out).write_text(text)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
