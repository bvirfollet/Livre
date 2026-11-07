"""Diagnostic de la propriete 1 du garde-fou 20.4 : C1 en fonction de la dispersion s, 100 stimuli x 5 graines de stimuli.
Depend de exp_B4_boucle_lente.py. Usage : python scripts/diag_B4_boucle_lente_prop1.py docs/results/diag_B4_boucle_lente_prop1_2026-11-07.json"""
import sys, os, math, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_B4_boucle_lente as L, exp_B4_efficacite as B
G=B.load_gram(2.0)
task=L.task_of(0,0)
g=torch.Generator().manual_seed(0)
P=B.INIT_SCALE*torch.randn(4,4,generator=g,dtype=torch.float64)
a_rand=B.build_a(P,torch.zeros(4,dtype=torch.float64))
om=B.stratified_omegas(np.random.default_rng(7_000_000))
a_learn,_,_=L.learn_task(om,task,G,L.N_LEARN)
z=np.log(B.stratified_omegas(np.random.default_rng(1))); z=z-z.mean()
lbar=math.log(math.sqrt(L.BAND[0]*L.BAND[1]))
S=[0.0,0.1,0.25,0.5,1.0,2.0]; seeds=[int(x) for x in sys.argv[2:]] or [101,102,103,104,105]
out={}
for name,a in (("aleatoire",a_rand),("apprise",a_learn)):
    M=np.zeros((len(seeds),len(S)))
    for i,sd in enumerate(seeds):
        pair=L.unlabeled_pair(100,sd,task["T0"])
        for j,s in enumerate(S):
            lw=torch.tensor(lbar+s*z,dtype=torch.float64)
            with torch.no_grad(): M[i,j]=float(L.criterion("C1",a,lw,G,task["T0"],pair))
        print(name,sd,np.round(M[i],3),flush=True)
    out[name]=M.tolist()
    print(name,"moyenne",np.round(M.mean(0),3),"ecart-type inter-graines",np.round(M.std(0,ddof=1),3),"argmax par graine",[S[k] for k in M.argmax(1)],flush=True)
json.dump({"S":S,"seeds":seeds,**out},open(sys.argv[1],"w"))
