"""Analytical engineering tools, independent of the frozen ML model."""
import math
from .physics import properties, exact_eff, reconstruct

def inverse_area(x, target_K):
    ch,cc,cmin,cr,_=properties(x)
    q=cc*(target_K-x[5])
    maximum=cmin*(x[4]-x[5])
    if not math.isfinite(target_K) or q<0 or q>=maximum:
        raise ValueError("Target must be at least the cold inlet and below the finite-area thermodynamic limit")
    e=q/maximum
    ntu=e/(1-e) if 1-cr<1e-12 else math.log1p(e*(1-cr)/(1-e))/(1-cr)
    return {"area_m2":ntu*cmin/x[6],"Q_kW":q/1000,"effectiveness":e,"NTU":ntu}

def economics(q_kw,hours,utilization,tariff):
    if not all(map(math.isfinite,(q_kw,hours,utilization,tariff))) or min(q_kw,hours,utilization,tariff)<0 or hours>8760 or utilization>1:
        raise ValueError("Invalid economics assumptions")
    energy=q_kw*hours*utilization
    return {"energy_kWh":energy,"gross_savings":energy*tariff}

def profile(x,points=51):
    ch,cc,_,cr,ntu=properties(x)
    p=reconstruct(x,exact_eff(cr,ntu))
    k=x[6]*x[7]*(1/cc-1/ch)
    def fraction(s):
        if abs(k)<1e-8: return s
        if k>0: return math.exp(k*(s-1))*(-math.expm1(-k*s))/(-math.expm1(-k))
        return math.expm1(k*s)/math.expm1(k)
    return [{"position":i/(points-1),"hot_K":x[4]+(p["Th_out_K"]-x[4])*fraction(i/(points-1)),"cold_K":p["Tc_out_K"]+(x[5]-p["Tc_out_K"])*fraction(i/(points-1))} for i in range(points)]

def sensitivity(x,field="A"):
    idx={"A":7,"U":6,"m_c":1}[field]
    results=[]
    for i in range(21):
        y=list(x); y[idx]*=.5+i*.05
        _,_,_,cr,ntu=properties(y)
        results.append({"input":y[idx],**reconstruct(y,exact_eff(cr,ntu))})
    return results
