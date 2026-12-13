import pytest
from app.toolkit import inverse_area,economics,profile,sensitivity
from app.physics import properties,exact_eff,reconstruct
X=[3,4,2500,4180,413.15,298.15,650,35]
def test_inverse_roundtrip():
    p=inverse_area(X,338.15)
    y=X.copy(); y[7]=p["area_m2"]
    *_,cr,ntu=properties(y)
    assert reconstruct(y,exact_eff(cr,ntu))["Tc_out_K"]==pytest.approx(338.15)
def test_impossible():
    with pytest.raises(ValueError): inverse_area(X,413.15)
def test_zero_area(): assert inverse_area(X,X[5])["area_m2"]==0
def test_economics():
    assert economics(100,8000,.8,150)=={"energy_kWh":640000,"gross_savings":96000000}
def test_invalid_economics():
    with pytest.raises(ValueError): economics(100,9000,.8,150)
def test_profile():
    p=profile(X); assert p[0]["hot_K"]==X[4]; assert p[-1]["cold_K"]==pytest.approx(X[5])
    assert all(t["hot_K"]>=t["cold_K"] for t in p)
def test_sensitivity():
    p=sensitivity(X); assert len(p)==21; assert p[0]["Q_kW"]<p[-1]["Q_kW"]
