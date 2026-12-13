"""Counter-current, single-phase, steady-state heat exchanger in SI units."""
import math
FIELDS=('m_h','m_c','cp_h','cp_c','Th_in','Tc_in','U','A')
LO=(.5,.5,1800,1800,360,280,100,5)
HI=(20,20,4200,4200,450,330,1500,200)
def properties(x):
    mh,mc,cph,cpc,th,tc,u,a=x
    ch,cc=mh*cph,mc*cpc
    cmin=min(ch,cc)
    return ch,cc,cmin,cmin/max(ch,cc),u*a/cmin

def exact_eff(cr,ntu):
    d=1-cr
    if d<=1e-12: return ntu/(1+ntu)
    z=-math.expm1(-ntu*d)
    return z/(d+cr*z)

def reconstruct(x,e):
    ch,cc,cmin,cr,ntu=properties(x)
    th,tc=x[4:6]
    q=e*cmin*(th-tc)
    ho,co=th-q/ch,tc+q/cc
    residual=max(abs(ch*(th-ho)-q),abs(cc*(co-tc)-q))/max(abs(q),1)
    # Entropy generation for constant cp, negligible pressure drop.
    entropy=ch*math.log(ho/th)+cc*math.log(co/tc)
    valid=all(map(math.isfinite,(e,q,ho,co,residual,entropy))) and 0<=e<=1 and tc-1e-8<=ho<=th+1e-8 and tc-1e-8<=co<=th+1e-8 and residual<=1e-3 and entropy>=-1e-6
    return dict(effectiveness=e,Th_out_K=ho,Tc_out_K=co,Q_kW=q/1000,NTU=ntu,Cr=cr,energy_error_pct=residual*100,entropy_generation_W_K=entropy,physical_valid=valid)
