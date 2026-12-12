"""Second-level tables from the games written by scorecard_v1.py.

  python scripts/scorecard_summary_v1.py --out runs/scorecard_v1

1. private advantage: what a team gains from hearing its own mate minus what it loses because the opponent hears it,
       (win_normal - win_a_deaf_mate) - (loss_normal - loss_b_deaf_opp)
   The three conditions use the same seeds and sides, so the interval comes from the per-game differences.
2. results against the reference learned opponents (normal games).
3. training map against the held-out map, same rule opponents.
Writes scorecard_summary.json and prints the tables; plays no games.
"""
import argparse
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scorecard_v1 import group_of, measures  # noqa: E402

RULES = ["solo", "split", "together", "split_eaves", "split_intercept"]  # the opponents of the map comparison
RULES_LISTEN = ["split_eaves", "split_intercept_read", "split_intercept"]


def paired(rows_n, rows_dm, rows_bo):
    """per-game private advantage, matched on (a, seed, side)"""
    k = lambda r: (r["a"], r["seed"], r["a_team"])  # noqa: E731
    dm = {k(r): r for r in rows_dm}
    bo = {k(r): r for r in rows_bo}
    gain, leak = [], []
    for r in rows_n:
        if k(r) in dm and k(r) in bo:
            gain.append((r["res"] == "win") - (dm[k(r)]["res"] == "win"))
            leak.append((r["res"] == "loss") - (bo[k(r)]["res"] == "loss"))
    n = len(gain)
    if n < 2:
        return None
    d = [g - x for g, x in zip(gain, leak)]
    mean = lambda v: sum(v) / n  # noqa: E731
    half = lambda v: 1.96 * math.sqrt(sum((x - mean(v)) ** 2 for x in v) / (n - 1) / n)  # noqa: E731
    return {"n": n, "gain": mean(gain), "gain_pm": half(gain), "leak": mean(leak), "leak_pm": half(leak), "private_adv": mean(d), "pm": half(d)}


def diff_pm(p1, n1, p2, n2):
    return 1.96 * math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/scorecard_v1")
    ap.add_argument("--train-map", default="cambridge_center")
    ap.add_argument("--test-map", default="birmingham_center")
    args = ap.parse_args()
    uniq = {}
    for line in open(os.path.join(args.out, "games.jsonl")):
        r = json.loads(line)
        uniq[(r["a"], r["b"], r["cond"], r["map"], r["start"], r["seed"], r["a_team"])] = r
    rows = list(uniq.values())
    learned = sorted({r["a"] for r in rows})
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]  # noqa: E731
    res = {"private_advantage": [], "reference_opponents": [], "maps": []}

    print("1. private advantage (training map)")
    print(f"{'opponent':13s} {'a':16s} {'n':>4s} {'gain':>12s} {'leak':>12s} {'private adv.':>14s}")
    opps = sorted({r["b"] for r in rows if r["cond"] == "a_deaf_mate"})
    for opp in opps:
        base = dict(b=opp, map=args.train_map)
        names = [a for a in learned if a != opp]
        for label, members in [(a, [a]) for a in names] + [(g, [a for a in names if group_of(a) == g]) for g in sorted({group_of(a) for a in names})] + [("all", names)]:
            pick = lambda c: [r for r in sel(cond=c, **base) if r["a"] in members]  # noqa: E731
            p = paired(pick("normal"), pick("a_deaf_mate"), pick("b_deaf_opp"))
            if p:
                res["private_advantage"].append(dict(a=label, b=opp, **p))
                print(f"{opp:13s} {label:16s} {p['n']:4d} {p['gain']:+6.2f}±{p['gain_pm']:.2f} {p['leak']:+6.2f}±{p['leak_pm']:.2f} {p['private_adv']:+8.2f}±{p['pm']:.2f}")

    print("\n2. against the reference learned opponents (normal games, training map)")
    refs = sorted({r["b"] for r in rows if r["cond"] == "normal"} - {"solo", "split", "together", "split_intercept", "split_eaves"})
    refs = [b for b in refs if all(sel(a=a, b=b, cond="normal", map=args.train_map) for a in learned if a != b)]
    print(f"{'a':16s} " + " ".join(f"{b:>16s}" for b in refs) + f" {'n':>5s} {'win':>5s} {'loss':>5s} {'net':>11s}")
    for a in learned:
        cells, pool = [], []
        for b in refs:
            g = [] if a == b else sel(a=a, b=b, cond="normal", map=args.train_map)
            pool += g
            cells.append(f"{'-':>16s}" if not g else f"{sum(r['res'] == 'win' for r in g) / len(g):8.2f}/{sum(r['res'] == 'loss' for r in g) / len(g):.2f}   ")
        n = len(pool)
        w, l = sum(r["res"] == "win" for r in pool) / n, sum(r["res"] == "loss" for r in pool) / n
        pm = 1.96 * math.sqrt((w + l - (w - l) ** 2) / n)
        res["reference_opponents"].append(dict(a=a, n=n, win=w, loss=l, net=w - l, net_pm=pm))
        print(f"{a:16s} " + " ".join(cells) + f" {n:5d} {w:5.2f} {l:5.2f} {w - l:+6.2f}±{pm:.2f}")

    on = lambda mp: {(r["a"], r["b"], r["seed"]) for r in sel(cond="normal", map=mp) if r["b"] in RULES}  # noqa: E731
    both = on(args.train_map) & on(args.test_map)  # the same pairs and seeds on the two maps
    print(f"\n3. {args.train_map} -> {args.test_map} (normal games, rule opponents pooled, pairs and seeds played on both maps)")
    print(f"{'a':16s} {'n':>4s} | {'win':>11s} {'saw1st':>11s} {'win|1st':>11s} {'win|2nd':>11s} {'prompt':>11s} | {'win change':>11s}")
    for label, members in [(a, [a]) for a in learned] + [(g, [a for a in learned if group_of(a) == g]) for g in sorted({group_of(a) for a in learned})] + [("all", learned)]:
        m = {}
        for mp in (args.train_map, args.test_map):
            g = [r for r in sel(cond="normal", map=mp) if r["a"] in members and (r["a"], r["b"], r["seed"]) in both]
            m[mp] = measures(g) if g else None
        tr, te = m[args.train_map], m[args.test_map]
        if not (tr and te):
            continue
        pm = diff_pm(tr["win"], tr["n"], te["win"], te["n"])
        res["maps"].append(dict(a=label, train={k: tr[k] for k in ("n", "win", "saw_first", "win_if_first", "win_if_second", "prompt_report", "leak")},
                                test={k: te[k] for k in ("n", "win", "saw_first", "win_if_first", "win_if_second", "prompt_report", "leak")}, win_change=te["win"] - tr["win"], pm=pm))
        num = lambda v: "   - " if v is None else f"{v:5.2f}"  # noqa: E731  (None: no game of that kind)
        pair = lambda k: f"{num(tr[k])}>{num(te[k]).strip():4s} "  # noqa: E731
        print(f"{label:16s} {te['n']:4d} | {pair('win')} {pair('saw_first')} {pair('win_if_first')} {pair('win_if_second')} {pair('prompt_report')} | {te['win'] - tr['win']:+6.2f}±{pm:.2f}")
    print("\n4. what a listening rule opponent got out of the messages (normal games, training map)")
    print("   leak = share of games in which one of its drones learned the target from the a team's messages; then, over the")
    print("   games a saw first: a's win rate without and with a leak (games), the leak cost; last, how it learned it, per drone")
    res["leak_how"] = []
    for opp in [b for b in opps if b in RULES_LISTEN]:
        names = sorted({r["a"] for r in sel(b=opp, cond="normal", map=args.train_map)})
        for label, members in [(g, [a for a in names if group_of(a) == g]) for g in sorted({group_of(a) for a in names})] + [("all", names)]:
            g = [r for r in sel(b=opp, cond="normal", map=args.train_map) if r["a"] in members]
            how = collections.Counter((k[2] if len(k) > 2 else "coord") for r in g for k in r["sb"]["knows"] if k and k[1] == "opp")
            leak = sum(any(k and k[1] == "opp" for k in r["sb"]["knows"]) for r in g) / len(g)
            # leak cost: among the games in which a saw the target strictly first, win rate without and with a leak
            first = [r for r in g if r["sa"]["seen"] is not None and (r["sb"]["seen"] is None or r["sa"]["seen"] < r["sb"]["seen"])]
            leaked = lambda r: any(k and k[1] == "opp" for k in r["sb"]["knows"])  # noqa: E731
            wr = lambda v: sum(r["res"] == "win" for r in v) / len(v) if v else None  # noqa: E731
            yes, no = [r for r in first if leaked(r)], [r for r in first if not leaked(r)]
            cost = None if not (yes and no) else wr(no) - wr(yes)
            res["leak_how"].append(dict(a=label, b=opp, n=len(g), leak=leak, how=dict(how), n_first=len(first), n_first_leaked=len(yes),
                                        win_first_no_leak=wr(no), win_first_leak=wr(yes), leak_cost=cost))
            f2 = lambda v: "   -" if v is None else f"{v:4.2f}"  # noqa: E731
            print(f"{opp:16s} {label:8s} {len(g):5d} {leak:5.2f}  first, no leak {f2(wr(no))} ({len(no)})  first, leak {f2(wr(yes))} ({len(yes)})"
                  f"  cost {'    -' if cost is None else f'{cost:+5.2f}'}  | " + " ".join(f"{k}:{v}" for k, v in sorted(how.items())))
    json.dump(res, open(os.path.join(args.out, "scorecard_summary.json"), "w"), indent=1)
