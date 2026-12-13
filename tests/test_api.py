import math,random
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.physics import exact_eff, LO, HI, reconstruct,properties
from app.service import Predictor
CASE=dict(m_h=2,m_c=3,cp_h=4000,cp_c=4000,Th_in=400,Tc_in=300,U=500,A=20)
@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c: yield c

def test_health(client):
    assert client.get('/health').json()=={'status':'ok'}
    assert client.get('/ready').status_code==200
    assert client.get('/v1/model').json()['synthetic_only']
    assert client.get('/').status_code==200

def test_ml(client):
    r=client.post('/v1/predict',json=CASE); assert r.status_code==200
    assert r.headers['X-Request-ID']; p=r.json()
    assert p['method']=='ml' and p['physical_valid']
    assert p['absolute_effectiveness_error']<.02
    assert p['energy_error_pct']<1e-8

def test_fallback(client):
    p=client.post('/v1/predict',json=CASE|{'U':2000}).json()
    assert p['outside_training_box'] and p['method']=='analytical'
    assert p['absolute_effectiveness_error']==0

def test_exact(client):
    p=client.post('/v1/predict',json=CASE|{'m_c':2,'mode':'analytical'}).json()
    assert p['effectiveness']==pytest.approx(1.25/2.25)
    assert p['Q_kW']==pytest.approx(800*1.25/2.25)

@pytest.mark.parametrize('change',[{'m_h':0},{'U':-1},{'Th_in':299},{'A':None},{'mode':'bad'},{'unknown':1},{'cp_c':'NaN'},{'Tc_in':0.1}])
def test_invalid(client,change): assert client.post('/v1/predict',json=CASE|change).status_code==422

def test_random_regression():
    p=Predictor(); rng=random.Random(2027); errs=[]
    for _ in range(500):
        x=[rng.uniform(lo,hi) for lo,hi in zip(LO,HI)]; r=p.predict(x)
        assert r['physical_valid'] and r['method']=='ml'
        exact=reconstruct(x,exact_eff(*properties(x)[-2:]))
        errs.append([(r[k]-exact[k])**2 for k in ('Th_out_K','Tc_out_K')])
    assert max(math.sqrt(sum(e[i] for e in errs)/len(errs)) for i in range(2))<2

def test_countercurrent_cross():
    x=[2,2,4000,4000,400,300,1000,200]; r=reconstruct(x,exact_eff(*properties(x)[-2:]))
    assert r['Tc_out_K']>r['Th_out_K'] and r['physical_valid']
