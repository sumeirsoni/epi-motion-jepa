"""Compare author and instrumented SIGReg forwards from the real post-calibration initial state."""
import copy,hashlib,json,os,random
from pathlib import Path
import lightning as pl
import numpy as np
import torch
import train_control as control

class Fake:
 logger=None
 def log(self,*a,**kw):pass
 def log_dict(self,*a,**kw):pass

def shatensor(t):return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def flat(tensors):return torch.cat([x.detach().float().reshape(-1).cpu() for x in tensors])
def vector_grad(params):return flat([p.grad if p.grad is not None else torch.zeros_like(p) for p in params])
def norm(x):return float(torch.linalg.vector_norm(x.double()))
def cmp(a,b):
 a=a.double();b=b.double();na=norm(a);nb=norm(b);dot=float(torch.dot(a,b))
 return {'norm_a':na,'norm_b':nb,'cosine':dot/(na*nb) if na and nb else None,'relative_l2':float(torch.linalg.vector_norm(a-b))/na if na else (0.0 if not nb else None),'max_abs_difference':float((a-b).abs().max())}
def rng_get():return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
def rng_set(s):random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])

class ParityCallback(pl.Callback):
 def on_train_start(self,trainer,module):
  assert len(trainer.optimizers)==1
  cfg=module.cfg;original_opt=trainer.optimizers[0]
  fixed=Path(os.environ['PUSHT_FIXED_BATCHES'])
  samples=torch.load(fixed,map_location='cpu',weights_only=False);assert len(samples)==3
  seed_state=rng_get();results={};vectors={}
  assert not original_opt.state, 'Expected initial optimizer state'
  assert cfg.trainer.precision in ('bf16-mixed','bf16')
  control.state['parity']=True
  for name in ('native','wrapper'):
   model,opt,sigreg=copy.deepcopy((module.model,original_opt,module.sigreg))
   assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in model.parameters()}
   model.train();params=list(model.parameters());before=flat(params)
   unit=Fake();unit.model=model;unit.sigreg=sigreg;unit.cfg=cfg;unit.global_step=0
   batch={k:(v.cuda().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k,v in samples[0].items()}
   batch['action']=torch.nan_to_num(batch['action'],0.0)
   expected_wood=control.author.add_static_episode_wood_torch(batch['pixels'],batch['episode_idx'],cfg.wood)
   expected_diff=control.delta(expected_wood,cfg);observed={}
   original_encode=model.encode;original_diff=model.encode_diff
   def capture_encode(info,*args,**kwargs):
    assert torch.equal(info['pixels'],expected_wood);observed['wood_sha256']=shatensor(info['pixels'])
    return original_encode(info,*args,**kwargs)
   def capture_diff(x,*args,**kwargs):
    assert torch.equal(x,expected_diff);observed['diff_sha256']=shatensor(x)
    return original_diff(x,*args,**kwargs)
   model.encode=capture_encode;model.encode_diff=capture_diff
   rng_set(seed_state);draws=[];torch_randn=torch.randn
   def record_randn(*args,**kw):
    z=torch_randn(*args,**kw)
    if z.ndim==2 and z.shape[-1]==1024:draws.append({'shape':list(z.shape),'sha256':shatensor(z)})
    return z
   torch.randn=record_randn
   try:
    with torch.autocast('cuda',torch.bfloat16):
     out=(control.epi.original_forward if name=='native' else control.wrapped_forward)(unit,batch,'fit',cfg)
     loss=out['loss']
    rng_after_forward={'cpu':shatensor(torch.get_rng_state()),'cuda':[shatensor(v) for v in torch.cuda.get_rng_state_all()]}
    loss.backward()
   finally:torch.randn=torch_randn
   grad=vector_grad(params);clip_before=float(torch.nn.utils.clip_grad_norm_(params,float(cfg.trainer.gradient_clip_val),error_if_nonfinite=True));clipped=vector_grad(params)
   # Also compare a nonzero-LR first AdamW step if the actual warmup starts at zero.
   alt_model,alt_opt=copy.deepcopy((model,opt))
   for p,q in zip(model.parameters(),alt_model.parameters()):q.grad=None if p.grad is None else p.grad.detach().clone()
   for g in alt_opt.param_groups:g['lr']=float(cfg.optimizer.lr)
   alt_before=flat(alt_model.parameters());alt_opt.step();alt_delta=flat(alt_model.parameters())-alt_before
   lr=[float(g['lr']) for g in opt.param_groups];opt.step();after=flat(params);delta=after-before
   m1=flat([opt.state[p]['exp_avg'] for p in params]);m2=flat([opt.state[p]['exp_avg_sq'] for p in params])
   losses={k:float(v.detach()) for k,v in out.items() if k=='loss' or k.startswith('loss_')}
   assert all(np.isfinite(v) for v in losses.values())
   assert set(observed)=={'wood_sha256','diff_sha256'}
   results[name]={'inputs':observed,'rng_after_forward':rng_after_forward,'losses':losses,'projections':draws,'clip_input_norm':clip_before,'optimizer_lrs':lr,'optimizer_state_entries_after_step':len(opt.state),'delta_norm':norm(delta),'supplemental_nonzero_lr':float(cfg.optimizer.lr),'supplemental_delta_norm':norm(alt_delta),'gradient_tensors_connected':sum(p.grad is not None for p in params)}
   vectors[name]={'gradient':grad,'clipped_gradient':clipped,'optimizer_delta':delta,'supplemental_delta':alt_delta,'optimizer_first_moment':m1,'optimizer_second_moment':m2}
   del model,opt,sigreg,alt_model,alt_opt,batch,out,params,before,after,grad,clipped,delta,alt_before,alt_delta,m1,m2
  rng_set(seed_state);control.state['parity']=False
  a=results['native'];b=results['wrapper'];assert a['inputs']==b['inputs'] and a['rng_after_forward']==b['rng_after_forward']
  assert a['projections']==b['projections'] and len(a['projections'])==2,a['projections']
  assert {tuple(d['shape']) for d in a['projections']}=={(192,1024),(8,1024)}
  assert a['losses'].keys()==b['losses'].keys()
  lossdiff={k:{'native':a['losses'][k],'wrapper':b['losses'][k],'abs_diff':abs(a['losses'][k]-b['losses'][k])} for k in a['losses']}
  assert all(v['abs_diff']<=max(1e-5,abs(v['native'])*1e-3) for v in lossdiff.values()),lossdiff
  comparisons={k:cmp(vectors['native'][k],vectors['wrapper'][k]) for k in vectors['native']}
  for k in ('gradient','clipped_gradient','supplemental_delta','optimizer_first_moment','optimizer_second_moment'):
   assert comparisons[k]['cosine'] is not None and comparisons[k]['cosine']>.999, (k,comparisons[k])
   assert comparisons[k]['relative_l2']<.01,(k,comparisons[k])
  if a['delta_norm'] or b['delta_norm']:
   assert comparisons['optimizer_delta']['cosine']>.999 and comparisons['optimizer_delta']['relative_l2']<.01
  report={'status':'PASS','mode':'post-calibration initial model, actual trainer optimizer state, no updates to training model','precision':str(cfg.trainer.precision),'gpu':torch.cuda.get_device_name(),'batch_sha256':{k:shatensor(v) for k,v in samples[0].items() if torch.is_tensor(v)},'calibration':json.loads((Path(cfg.run_dir)/'full-epi-calibration.json').read_text()),'results':results,'loss_comparison':lossdiff,'vector_comparison':comparisons,'note':'Native and wrapper use independent deep copies of the same initialized model, SIGReg module and actual optimizer, identical input, torch RNG and BF16 autocast; projection hashes verify both draws. Gradients and optimizer deltas are compared before the control run is permitted. Supplemental first step uses configured nonzero LR, useful if warmup makes the real first delta zero.'}
  path=Path(cfg.run_dir).parents[1]/'parity-verification.json';path.write_text(json.dumps(report,indent=2)+'\n')
  print('PARITY_PASS',json.dumps(report),flush=True)
  raise SystemExit(0)
