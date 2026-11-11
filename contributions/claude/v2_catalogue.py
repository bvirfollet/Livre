import numpy as np, sys, plaque2 as p
seeds = range(int(sys.argv[1]), int(sys.argv[2]))
for s in seeds:
    XI, used, det = p.make(s); m = p.Mem(XI)
    att = m.catalogue(400, np.random.default_rng(s))
    out = []
    for A in att:
        fr, _ = m.bdg(A["psi"]); A["f0"] = fr[0]
        out.append(f"{A['name']}:{A['n']/4:.0f}%·f0={fr[0]:.3f}")
    names = [A["name"] for A in att]
    print(s, f"{len(att)} vallées", "illusions:", "A1'" in names, "A2'" in names, "|", "  ".join(out), flush=True)
