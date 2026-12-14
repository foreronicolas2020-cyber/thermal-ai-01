from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict, model_validator
from .physics import FIELDS
from .service import Predictor
import logging,time,uuid,torch
log=logging.getLogger('uvicorn.error')
class Inputs(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    m_h:float=Field(gt=0,le=10000,description='kg/s'); m_c:float=Field(gt=0,le=10000)
    cp_h:float=Field(gt=0,le=100000); cp_c:float=Field(gt=0,le=100000)
    Th_in:float=Field(gt=0,le=2000); Tc_in:float=Field(gt=0,le=2000)
    U:float=Field(gt=0,le=100000); A:float=Field(gt=0,le=100000)
    mode:Literal['auto','analytical']='auto'
    @model_validator(mode='after')
    def check(self):
        if self.Th_in<=self.Tc_in: raise ValueError('Th_in must exceed Tc_in')
        if min(self.m_h,self.m_c,self.cp_h,self.cp_c,self.U,self.A)<1e-6: raise ValueError('Positive transport inputs must be >= 1e-6')
        if self.Tc_in<1: raise ValueError('Temperatures must be >= 1 K')
        return self
class Prediction(BaseModel):
    effectiveness:float; Th_out_K:float; Tc_out_K:float; Q_kW:float; NTU:float; Cr:float
    energy_error_pct:float; entropy_generation_W_K:float; physical_valid:bool
    method:Literal['ml','analytical']; fallback_reason:str|None; outside_training_box:bool
    reference_effectiveness:float; absolute_effectiveness_error:float; model_version:str
@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(1)
    app.state.predictor=Predictor(); yield
app=FastAPI(title='Thermal AI 01',version='1.1.0',lifespan=lifespan)
@app.middleware('http')
async def trace(request,call_next):
    rid=uuid.uuid4().hex; t=time.perf_counter(); response=await call_next(request)
    response.headers['X-Request-ID']=rid
    response.headers['X-Process-Time-ms']=f'{(time.perf_counter()-t)*1000:.3f}'
    log.info('request=%s method=%s path=%s status=%s elapsed_ms=%s',rid,request.method,request.url.path,response.status_code,response.headers['X-Process-Time-ms'])
    return response
@app.get('/',include_in_schema=False)
def dashboard(): return FileResponse(Path(__file__).with_name('dashboard.html'))
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/ready')
def ready(request:Request):
    if not hasattr(request.app.state,'predictor'): raise HTTPException(503,'Model not loaded')
    return {'status':'ready','model_version':'1.0.0'}
@app.get('/v1/model')
def metadata(request:Request): return request.app.state.predictor.manifest
@app.post('/v1/predict',response_model=Prediction)
def predict(payload:Inputs,request:Request):
    return request.app.state.predictor.predict([getattr(payload,k) for k in FIELDS],payload.mode)

from .toolkit import inverse_area, economics, profile, sensitivity

class EngineeringInputs(Inputs):
    target_K: float = Field(gt=0,le=2000)
    hours: float = Field(default=8000,ge=0,le=8760)
    utilization: float = Field(default=.8,ge=0,le=1)
    tariff: float = Field(default=150,ge=0,le=1e12)
    sensitivity_field: Literal['A','U','m_c']='A'

@app.get('/toolkit',include_in_schema=False)
def toolkit_page(): return FileResponse(Path(__file__).with_name('toolkit.html'))

@app.post('/v1/engineering')
def engineering(payload:EngineeringInputs,request:Request):
    x=[getattr(payload,k) for k in FIELDS]
    p=request.app.state.predictor.predict(x,payload.mode)
    ref=request.app.state.predictor.predict(x,'analytical')
    try: design=inverse_area(x,payload.target_K)
    except ValueError as e: design={'error':str(e)}
    return {'prediction':p,'analytical':ref,'design':design,'profile':profile(x),'sensitivity':sensitivity(x,payload.sensitivity_field),'economics':economics(ref['Q_kW'],payload.hours,payload.utilization,payload.tariff)}

class Batch(BaseModel):
    rows:list[Inputs]=Field(min_length=1,max_length=500)

@app.post('/v1/batch')
def batch(payload:Batch,request:Request):
    return {'rows':[request.app.state.predictor.predict([getattr(row,k) for k in FIELDS],row.mode) for row in payload.rows]}
