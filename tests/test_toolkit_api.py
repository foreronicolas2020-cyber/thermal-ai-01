import pytest
from fastapi.testclient import TestClient
from app.main import app

CASE=dict(m_h=3,m_c=4,cp_h=2500,cp_c=4180,Th_in=413.15,Tc_in=298.15,U=650,A=35)
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_engineering_endpoint(client):
    response=client.post("/v1/engineering",json={**CASE,"target_K":338.15})
    assert response.status_code==200
    p=response.json()
    assert p["prediction"]["method"]=="ml"
    assert p["analytical"]["method"]=="analytical"
    assert p["prediction"]["physical_valid"]
    assert p["analytical"]["Tc_out_K"]>338.15
    assert len(p["profile"])==51
    assert len(p["sensitivity"])==21
    assert p["design"]["area_m2"]>0
    assert p["economics"]["energy_kWh"]==pytest.approx(p["analytical"]["Q_kW"]*8000*.8)

def test_unreachable_target(client):
    p=client.post("/v1/engineering",json={**CASE,"target_K":413.15})
    assert p.status_code==200
    assert "error" in p.json()["design"]

def test_batch_endpoint(client):
    p=client.post("/v1/batch",json={"rows":[CASE,{**CASE,"U":2000}]})
    assert p.status_code==200
    assert [x["method"] for x in p.json()["rows"]]==["ml","analytical"]

def test_invalid_batch(client):
    assert client.post("/v1/batch",json={"rows":[]}).status_code==422
    assert client.post("/v1/batch",json={"rows":[CASE,{**CASE,"A":0}]}).status_code==422

def test_invalid_tariff(client):
    assert client.post("/v1/engineering",json={**CASE,"target_K":338.15,"tariff":1e13}).status_code==422
