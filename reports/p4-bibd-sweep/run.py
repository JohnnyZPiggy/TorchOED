import json, platform, statistics, subprocess, time
from pathlib import Path
import torch
from torchoed import effects_coding, optimal_design

torch.set_num_threads(1)
p = Path(__file__).resolve().parent
SIZES = [(6, 10, 3), (7, 7, 3), (8, 14, 4), (9, 12, 3), (10, 15, 4), (11, 11, 5), (13, 13, 4), (15, 35, 3), (16, 20, 4)]

def bibd_score(ids,v,b,k):
    N=torch.nn.functional.one_hot(ids,num_classes=v).reshape(b,k,v).sum(1).T.double();rep=N.sum(1);C=torch.diag(rep)-N@N.T/k
    eig=torch.linalg.eigvalsh(C)[1:];lam=b*k*(k-1)/(v*(v-1));con=N@N.T;off=~torch.eye(v,dtype=torch.bool)
    eff=float(torch.exp((eig.log().sum()-(v-1)*torch.log(C.new_tensor(lam*v/k)))/(v-1)))
    return dict(efficiency=eff,BIBD=bool((N<=1).all() and (rep==rep[0]).all() and (con[off]==lam).all()),replications=rep.tolist(),nonzero_eigenvalues=eig.tolist(),ids=ids.tolist())

fano = torch.tensor([[0, 1, 2], [0, 3, 4], [0, 5, 6], [1, 3, 5], [1, 4, 6], [2, 3, 6], [2, 4, 5]]).flatten()
assert abs(bibd_score(fano, 7, 7, 3)["efficiency"] - 1) <= 1e-12

rows, started = [], time.perf_counter()
for v, b, k in SIZES:
    F, lam_vk = effects_coding(torch.arange(v).repeat_interleave(b), v), b * (k - 1) / (v - 1)
    for seed in range(5):
        row, tick = dict(v=v, b=b, k=k, criterion="D", seed=seed), time.perf_counter()
        try:
            res = optimal_design(F, b * k, criterion="D", blocks=[k] * b, generator=torch.Generator().manual_seed(seed))
            scored = bibd_score(res["ids"] // b, v, b, k)
            if scored["BIBD"]:
                assert all(abs(e - lam_vk) <= 1e-12 * abs(lam_vk) for e in scored["nonzero_eigenvalues"])
            row.update(status="PASS", verdict="MATCH" if scored["efficiency"] >= 1 - 1e-9 else "NO MATCH", **scored)
        except ValueError as exc:
            row.update(status="NOT_RUN", verdict="NOT_RUN", reason=str(exc))
        row["wall_seconds"] = time.perf_counter() - tick
        rows.append(row)
        print(f"({v},{b},{k}) s={seed} {row['status']} eff={row.get('efficiency')} BIBD={row.get('BIBD')} {row['wall_seconds']:.3f}s", flush=True)

total_s = time.perf_counter() - started
sha = subprocess.check_output(["git", "rev-parse", "origin/main"], text=True).strip()
by_size = []
for v, b, k in SIZES:
    sub = [r for r in rows if (r["v"], r["b"], r["k"]) == (v, b, k)]
    by_size.append(dict(v=v, b=b, k=k, match_count=sum(r["verdict"] == "MATCH" for r in sub), bibd_count=sum(bool(r.get("BIBD")) for r in sub), median_wall_seconds=statistics.median(r["wall_seconds"] for r in sub)))

out = dict(source_sha=sha, python=platform.python_version(), torch=torch.__version__, cpu="AMD Ryzen 7 4800H", cpu_platform=platform.processor(), threads=1, total_wall_seconds=total_s, oracles="Fano efficiency 1 (1e-12) and BIBD nonzero eigenvalues == lam*v/k (rtol 1e-12) PASS", by_size=by_size, rows=rows)
(p / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

lines = [
    "# P4 BIBD sweep (#942)",
    f"Source `{sha}`; Python {out['python']}, torch {out['torch']}, CPU {out['cpu']}, 1 thread; total {total_s:.2f} s.",
    "Command: `python reports/p4-bibd-sweep/run.py`; criterion D, seeds 0-4, treatment = id // b, defaults otherwise.",
    f"Oracles: {out['oracles']}.",
    "| (v, b, k) | MATCH/5 | BIBD/5 | median s | seeds 0-4 (eff, BIBD, s) |",
    "|---|---|---|---|---|",
]
for s in by_size:
    sub = [r for r in rows if (r["v"], r["b"], r["k"]) == (s["v"], s["b"], s["k"])]
    detail = "; ".join(f"{r['seed']}:{r['efficiency']:.6f}/{'Y' if r['BIBD'] else 'N'}/{r['wall_seconds']:.2f}s" if r["status"] == "PASS" else f"{r['seed']}:NOT_RUN" for r in sub)
    lines.append(f"| ({s['v']}, {s['b']}, {s['k']}) | {s['match_count']}/5 | {s['bibd_count']}/5 | {s['median_wall_seconds']:.3f} | {detail} |")
lines.append("Timings reflect local AMD Ryzen 7 4800H load and are not compared across Engineers; full 45-call data in results.json.")
(p / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
