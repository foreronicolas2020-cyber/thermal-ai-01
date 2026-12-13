import hashlib,json,math
from pathlib import Path
import torch
from torch import nn
from .physics import FIELDS,LO,HI,properties,exact_eff,reconstruct

class Predictor:
    def __init__(self, path=None):
        p=Path(path or Path(__file__).resolve().parents[1]/'models')
        for name,digest in json.loads((p/'checksums.json').read_text()).items():
            if hashlib.sha256((p/name).read_bytes()).hexdigest()!=digest: raise RuntimeError('Artifact checksum mismatch: '+name)
        self.manifest=json.loads((p/'manifest.json').read_text())
        if self.manifest['features']!=list(FIELDS) or self.manifest['winner']!='Constrained MLP': raise RuntimeError('Incompatible model manifest')
        s=json.loads((p/'scaler.json').read_text()); self.mean=torch.tensor(s['mean'],dtype=torch.float64); self.scale=torch.tensor(s['scale'],dtype=torch.float64)
        self.net=nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1),nn.Sigmoid())
        self.net.load_state_dict(torch.load(p/'model.pt',map_location='cpu',weights_only=True)); self.net.eval()
    def predict(self,x,mode='auto'):
        _,_,_,cr,ntu=properties(x)
        outside=any(not lo<=v<=hi for v,lo,hi in zip(x,LO,HI))
        reference=exact_eff(cr,ntu)
        reason=None
        if mode=='analytical' or outside:
            e=reference; method='analytical'; reason='requested' if mode=='analytical' else 'outside_training_box'
        else:
            with torch.inference_mode(): e=float(self.net(((torch.tensor([math.log1p(ntu),cr],dtype=torch.float64)-self.mean)/self.scale).float()).item())
            method='ml'
            if not reconstruct(x,e)['physical_valid']:
                e=reference; method='analytical'; reason='physical_guard'
        result=reconstruct(x,e)
        if not result['physical_valid']: raise RuntimeError('Physical validation failed')
        return dict(**result,method=method,fallback_reason=reason,outside_training_box=outside,reference_effectiveness=reference,absolute_effectiveness_error=abs(e-reference),model_version='1.0.0')
