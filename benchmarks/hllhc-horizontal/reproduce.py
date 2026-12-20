"""Reanalyse the frozen simulation records. No tracking, model solves or network access."""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parent
MIC, ILS = "micado", "ils"
M, B = "miqp_gram_warm", "benders_warm"
MC, BC, PEAK = "miqp_gram_cold", "benders_cold", "linf_warm"
ARMS = [MIC, ILS, M, B, MC, BC, PEAK]
SEEDS = list(range(7001, 7011))
TIE = 0.01
LABEL = {MIC: "MICADO", ILS: "ILS", M: "MIQP warm", B: "Benders warm",
         MC: "MIQP cold", BC: "Benders cold", PEAK: "Peak MILP"}


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def records(name):
    with (ROOT / "data" / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def vectors(name):
    with (ROOT / "data" / name).open(encoding="utf8", newline="") as f:
        rows = csv.reader(f)
        columns = next(rows)[1:]
        require(len(set(columns)) == len(columns), name)
        data = {}
        for key, *values in rows:
            require(key not in data and len(values) == len(columns), name)
            data[key] = np.array(values, dtype=float)
            require(np.isfinite(data[key]).all(), key)
        return columns, data


def close(x, y, where):
    require(math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-9), where)


def design():
    for seed in list(range(1, 6)) + SEEDS:
        dev = seed < 7000
        for u in ([2] if dev else [2, 3]):
            yield seed, u, None, MIC
            yield seed, u, 60, PEAK
            for s in (12, 60):
                for a in [ILS, M, B, MC, BC] + (["miqp_resid_cold", "miqp_resid_warm"] if dev else []):
                    yield seed, u, s, a


def small_checks():
    rows = records("small.csv")
    keys = set(itertools.product((1, 2), (2, 3), (14, 22), ("ils", "gram", "resid", "benders")))
    unique = {}
    errors = []
    for r in rows:
        n = int(r["candidates"])
        key = (int(r["seed"]), int(r["u_urad"]), n, r["method"])
        keys.remove(key)
        optimum = float(r["optimum_mm2"])
        require(unique.setdefault(key[:3], optimum) == optimum, key)
        require(math.comb(n, 5) == int(r["supports"]), key)
        err = abs(float(r["sse_mm2"]) - optimum) / optimum
        errors.append(err)
        require(err <= 1e-6, key)
        if r["method"] != ILS:
            require(r["status"] == "OPTIMAL" and abs(float(r["checked_gap"])) <= 1e-6
                    and float(r["solver_gap"]) <= 1e-6, key)
    require(not keys, "incomplete small checks")
    return dict(cases=len(unique), supports=sum(math.comb(k[2], 5) for k in unique),
                max_relative_error=max(errors))


def load():
    names, matrix = vectors("response.csv")
    bpms, initial = vectors("input_m.csv")
    second, orbit = vectors("orbit_um.csv")
    require(len(names) == 281 and len(bpms) == 567 and second == bpms == list(matrix), "element order")
    response = np.stack(list(matrix.values()))
    repeat = {}
    for r in records("repeat_um.csv"):
        require(r["id"] not in repeat, "duplicate replay")
        repeat[r["id"]] = r
    kicks = defaultdict(dict)
    for row in records("kicks.csv"):
        ident, j, t = row["id"], int(row["index"]), float(row["kick_urad"])
        require(0 <= j < len(names) and names[j] == row["corrector"] and j not in kicks[ident], ident)
        require(math.isfinite(t) and t != 0, ident)
        kicks[ident][j] = t

    grid, valid_ids, orders = {}, set(), defaultdict(list)
    deltas = []
    for r in records("attempts.csv"):
        a, ident = r["method"], r["id"]
        s, u = int(r["seed"]), int(r["u_urad"])
        b = int(r["budget_s"]) if r["budget_s"] else None
        key = s, u, b, a
        phase = "P2" if s < 7000 else "P3"
        require(r["phase"] == phase and ident == f"{phase}-{s}-{u}-{b or 'ref'}-{a}", key)
        require(key not in grid and r["valid"] in ("0", "1"), key)
        orders[s].append(int(r["order"]))
        grid[key] = r
        r["valid"] = r["valid"] == "1"
        r["overrun"] = max(0., float(r["attempt_s"]) - b) if b else 0.
        if not r["valid"]:
            require(r["status"] == "PREP_TIMEOUT" and r["overrun"] > 0
                    and not any(r[k] for k in ("rms6_um", "peak6_um", "obj", "decision_s", "sol_count"))
                    and r["verified"] == "0", key)
            continue
        valid_ids.add(ident)
        close(r["decision_s"], r["attempt_s"], key)
        close(float(r["setup_s"]) + float(r["total_s"]), r["with_setup_s"], key)
        require(float(r["total_s"]) >= float(r["decision_s"]) + float(r["replay64_s"]), key)
        support = kicks[ident]
        require(0 < len(support) <= 5 and max(map(abs, support.values())) <= u * (1 + 1e-9), key)
        r["support"] = set(support)
        # R is in m/rad, x0 in m, kick in microradians. Work directly in mm.
        residual = initial[str(s)] * 1e3
        for j, t in support.items():
            residual = residual + response[:, j] * (t * 1e-3)
        sse = math.fsum(float(q) ** 2 for q in residual)
        peak = float(max(abs(residual)))
        close(sse, r["sse_mm2"], key)
        close(peak * 1e3, r["lin_peak_um"], key)
        r["sse"] = sse
        require(r["objective"] == ("peak_mm" if a == PEAK else "sse_mm2"), key)
        if a in (MIC, ILS):
            require(r["verified"] == "0" and not r["sol_count"] and not r["obj"], key)
        else:
            obj = peak if a == PEAK else sse
            gap = (obj - float(r["bound"])) / obj
            close(gap, r["checked_gap"], key)
            require(int(r["sol_count"]) > 0 and r["status"] in ("OPTIMAL", "TIME_LIMIT")
                    and float(r["raw_max"]) <= 1e-5 and gap >= -1e-5
                    and abs(obj - float(r["obj"])) <= 1e-5 * obj, key)
            proof = r["status"] == "OPTIMAL" and max(abs(gap), float(r["gap"])) <= 1e-4
            require(int(r["verified"]) == int(proof), key)
        x = orbit[ident]
        r["rms"] = math.sqrt(math.fsum(float(q) ** 2 for q in x) / len(x))
        r["peak"] = float(max(abs(x)))
        close(r["rms"], r["rms6_um"], key)
        close(r["peak"], r["peak6_um"], key)
        for metric in ("rms6_um", "peak6_um", "rms4_um", "peak4_um"):
            deltas.append(abs(float(r[metric]) - float(repeat[ident][metric])))
    require(set(grid) == set(design()), "missing or extra rows")
    require(set(orbit) == set(repeat) == set(kicks) == valid_ids, "invalid outcome linkage")
    require({str(s) for s in orders} == set(initial), "missing scenario")
    require(all(sorted(v) == list(range(len(v))) for v in orders.values()), "run order")
    require(max(deltas) <= .001, "replay discrepancy")
    return grid, max(deltas)


def signed_rank(deltas):
    """Exact two-sided sign enumeration with average ranks, doubled for integer arithmetic."""
    d = [x for x in deltas if abs(x) > TIE]
    if not d:
        return 1.0
    absolute = sorted(map(abs, d))
    ranks = [2 * absolute.index(abs(x)) + absolute.count(abs(x)) + 1 for x in d]
    observed = abs(sum(rank if x > 0 else -rank for rank, x in zip(ranks, d)))
    hits = sum(abs(sum(s * r for s, r in zip(sign, ranks))) >= observed
               for sign in itertools.product((-1, 1), repeat=len(ranks)))
    return hits / 2 ** len(ranks)


def compare(left, right, metric, primary):
    d = [a[metric] - b[metric] for a, b in zip(left, right, strict=True)]
    rel = np.array([x / b[metric] * 100 for x, b in zip(d, right)])
    info = dict(n=len(d), median_pct=median(rel.tolist()),
                lower=sum(x < -TIE for x in d), tied=sum(abs(x) <= TIE for x in d),
                higher=sum(x > TIE for x in d))
    if primary:
        require(len(rel) == 10, "incomplete primary contrast")
        rng = np.random.default_rng(12345)
        boot = np.median(rel[rng.integers(0, len(rel), (10000, len(rel)))], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        info.update(low_pct=float(lo), high_pct=float(hi), p=signed_rank(d))
    return info


def paired(grid, u, a, b, ref, ref_b):
    left, right, omitted = [], [], []
    for s in SEEDS:
        x, y = grid[s, u, b, a], grid[s, u, ref_b, ref]
        if x["valid"] and y["valid"]:
            left.append(x)
            right.append(y)
        else:
            omitted.append(s)
    return left, right, " ".join(map(str, omitted))


def analyse():
    grid, discrepancy = load()
    dev = [r for r in grid.values() if r["phase"] == "P2"]
    val = [r for r in grid.values() if r["phase"] == "P3"]
    medians = {}
    for form in ("gram", "resid"):
        rows = [r for r in dev if r["valid"] and r["method"] == f"miqp_{form}_warm"
                and r["budget_s"] == "60"]
        if len(rows) == 5:
            medians[form] = median(r["sse"] for r in rows)
    chosen = min(medians, key=medians.get)
    require(chosen == "gram", "form selection mismatch")
    invalid = [r["id"] for r in val if not r["valid"]]
    optimized = [r for r in val if r["sol_count"]]
    maximum = max(r["overrun"] for r in val)
    diagnostics = dict(small=small_checks(), development=len(dev), warm_medians_mm2=medians,
                       selected=chosen, validation=len(val), validation_seeds=len(SEEDS),
                       invalid=invalid, status_counts=dict(Counter(r["status"] for r in val)),
                       optimization_calls=len(optimized), verified=sum(int(r["verified"]) for r in optimized),
                       max_overrun_s=maximum, P4_allowed=not invalid and maximum <= 5,
                       max_valid_overrun_s=max(r["overrun"] for r in val if r["valid"]),
                       checked_replays=sum(r["valid"] for r in grid.values()), max_repeat_error_um=discrepancy)
    require(not diagnostics["P4_allowed"], "expansion rule")
    cells, budgets, primary = [], [], []
    for u in (2, 3):
        for b in (60, 12):
            for a in ARMS:
                if b == 12 and a == PEAK:
                    continue
                runs = [grid[s, u, None if a == MIC else b, a] for s in SEEDS]
                valid = [r for r in runs if r["valid"]]
                cells.append(dict(u_urad=u, context_s=b, method=a, valid=len(valid),
                                  prep_timeout=len(runs) - len(valid),
                                  time_limit=sum(r["status"] == "TIME_LIMIT" for r in valid),
                                  verified=sum(int(r["verified"]) for r in valid),
                                  rms_um=median(r["rms"] for r in valid), peak_um=median(r["peak"] for r in valid),
                                  decision_s=median(float(r["decision_s"]) for r in valid),
                                  decision_plus_6d_s=median(float(r["decision_s"]) + float(r["replay6_s"]) for r in valid),
                                  total_s=median(float(r["total_s"]) for r in valid),
                                  checked_gap=median(float(r["checked_gap"]) for r in valid) if a not in (MIC, ILS) else ""))
        for a in [ILS, M, B, MC, BC]:
            long, short, omitted = paired(grid, u, a, 60, a, 12)
            for metric in ("rms", "peak"):
                budgets.append(dict(u_urad=u, method=a, metric=metric, omitted=omitted,
                                    short_um=median(r[metric] for r in short), long_um=median(r[metric] for r in long),
                                    **compare(long, short, metric, False)))
    for a, ref in [(M, ILS), (M, MIC), (B, M)]:
        left, right, missing = paired(grid, 2, a, 60, ref, None if ref == MIC else 60)
        require(not missing, "missing primary pair")
        for metric in ("rms", "peak"):
            primary.append(dict(candidate=a, reference=ref, metric=metric, **compare(left, right, metric, True)))
    running = 0.0
    for pos, row in enumerate(sorted(primary, key=lambda x: x["p"])):
        running = max(running, min(1., (6 - pos) * row["p"]))
        row["holm"] = running
        row["supported"] = running < .05 and (row["low_pct"] > 0 or row["high_pct"] < 0)
    direct, local, _ = paired(grid, 2, M, 60, ILS, 60)
    diagnostics["same_support"] = sum(x["support"] == y["support"] for x, y in zip(direct, local))
    diagnostics["rms_down_peak_up"] = [int(x["seed"]) for x, y in zip(direct, local)
                                       if x["rms"] - y["rms"] < -TIE and x["peak"] - y["peak"] > TIE]
    diagnostics["both_lower_vs_micado"] = {}
    for method in [ILS, M]:
        left, right, _ = paired(grid, 2, method, 60, MIC, None)
        diagnostics["both_lower_vs_micado"][method] = sum(
            x["rms"] - y["rms"] < -TIE and x["peak"] - y["peak"] < -TIE for x, y in zip(left, right))
    return diagnostics, cells, primary, budgets


def markdown(cells, primary, budgets):
    lines = ["| Method | RMS (µm) | Peak (µm) | Decision (s) | With checks (s) | Verified / 10 |",
             "|:--|--:|--:|--:|--:|--:|"]
    for r in cells:
        if r["u_urad"] == 2 and r["context_s"] == 60:
            proof = str(r["verified"]) if r["method"] not in (MIC, ILS) else "—"
            lines.append(f"| {LABEL[r['method']]} | {r['rms_um']:.2f} | {r['peak_um']:.2f} | "
                         f"{r['decision_s']:.2f} | {r['total_s']:.2f} | {proof} |")
    lines += ["", "### Prespecified paired contrasts", "",
              "| Candidate vs reference | Metric | Lower / tied / higher | Median change (%) | 95% interval (%) | Holm p |",
              "|:--|:--|--:|--:|--:|--:|"]
    def fmt(x):
        return f"{x:.2f}" if abs(x) >= .005 else "0.00"
    for r in primary:
        lines.append(f"| {LABEL[r['candidate']]} vs {LABEL[r['reference']]} | {r['metric'].upper()} | "
                     f"{r['lower']} / {r['tied']} / {r['higher']} | {fmt(r['median_pct'])} | "
                     f"[{fmt(r['low_pct'])}, {fmt(r['high_pct'])}] | {r['holm']:.5g} |")
    lines += ["", "### Matched budgets at 2 µrad", "",
              "These descriptive medians use the intersection of valid seeds within each method. "
              "The two nine-seed groups differ. Changes are paired, with 12 s as the reference.", "",
              "| Method | Metric | Pairs | Omitted seed | 12 s (µm) | 60 s (µm) | Median change (%) |",
              "|:--|:--|--:|--:|--:|--:|--:|"]
    for r in budgets:
        if r["u_urad"] == 2 and r["method"] in (ILS, M, B):
            lines.append(f"| {LABEL[r['method']]} | {r['metric'].upper()} | {r['n']} | {r['omitted'] or '—'} | "
                         f"{r['short_um']:.2f} | {r['long_um']:.2f} | {fmt(r['median_pct'])} |")
    return "\n".join(lines)


def output(path, text, write):
    # Compare decoded text so Windows checkout line endings do not affect the result.
    if write:
        path.write_text(text, encoding="utf8", newline="\n")
    require(path.read_text(encoding="utf8") == text, f"out of date: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh tables and marked README section")
    write = parser.parse_args().write
    diag, cells, primary, budgets = analyse()
    if write:
        (ROOT / "tables").mkdir(exist_ok=True)
    for name, rows in [("cells", cells), ("primary", primary), ("budgets", budgets)]:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        output(ROOT / "tables" / (name + ".csv"), buf.getvalue(), write)
    output(ROOT / "tables/diagnostics.json", json.dumps(diag, indent=2, sort_keys=True) + "\n", write)
    target = ROOT / "README.md"
    first, last = "<!-- tables:start -->", "<!-- tables:end -->"
    before, body = target.read_text(encoding="utf8").split(first)
    _, after = body.split(last)
    output(target, before + first + "\n" + markdown(cells, primary, budgets) + "\n" + last + after, write)
    print("Verified", diag["development"], "development rows,", diag["validation"],
          "validation rows,", diag["checked_replays"], "replays and all tables.")


if __name__ == "__main__":
    main()

