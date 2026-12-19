"""Author MotionJEPA with both frame and difference Epi scores."""
import hashlib,json,os,random,sys
from pathlib import Path
import lightning as pl
import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose,initialize_config_dir
repo=Path(os.environ['MOTIONJEPA_REPO']).resolve()
diag=Path(__file__).resolve().parent
sys.path[:0]=[str(diag),str(repo)]
import train as author
import frame_epi_train as epi

SMOKE=os.environ.get('SMOKE')=='1'
state={'sd0':None,'diff_pixels':None,'diff_target':None,'encoded_wood':None,'rows':[],'steps':0,'hash':hashlib.sha256()}
diff_reservoir=None

def sha(x):return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def delta(pixels,cfg):
 x=pixels[:,1:]-pixels[:,:-1]
 if cfg.diff_image.image_size != pixels.size(-1):
  shape=x.shape
  x=F.interpolate(x.reshape(-1,*shape[-3:]),size=(cfg.diff_image.image_size,cfg.diff_image.image_size),mode='bilinear',align_corners=False).view(*shape[:-2],cfg.diff_image.image_size,cfg.diff_image.image_size)
 return x

def getnorm(loss,params):
 gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
 valid=[g.detach().float().square().sum() for g in gs if g is not None]
 return {'norm':float(torch.sqrt(torch.stack(valid).sum()).cpu()) if valid else None,'connected_tensors':sum(g is not None for g in gs),'tensors':len(params)}

def wrapped_forward(module,batch,stage,cfg):
 train=stage in ('fit','train')
 assert cfg.diff_image.enabled and cfg.diff_image.image_size==112 and cfg.diff_image.latent_dim==8
 assert float(cfg.loss.weights.sigreg)==.25 and float(cfg.loss.weights.sigreg_diff_image)==2 and float(cfg.loss.weights.diff_image_latent_prediction)==.5
 capture=train and (state['steps']<3 or state['steps']%10000==0)
 if train:
  for key in ('episode_idx','action','proprio','state'):
   state['hash'].update(key.encode());state['hash'].update(batch[key].detach().contiguous().cpu().numpy().tobytes())
 oldenc=module.model.encode;olddiff=module.model.encode_diff;oldsig=module.sigreg.forward
 def checked_encode(info,*a,**kw):
  state['encoded_wood']=info['pixels']
  assert torch.equal(epi.state['pixels'],info['pixels']), 'frame observer and encoder differ'
  return oldenc(info,*a,**kw)
 def checked_diff(x,*a,**kw):
  assert state['encoded_wood'] is not None
  assert tuple(x.shape[-3:])==(3,112,112)
  if capture:assert torch.equal(x,delta(state['encoded_wood'],cfg)), 'difference input mismatch'
  y=olddiff(x,*a,**kw)
  assert y.shape[:2]==x.shape[:2] and y.shape[-1]==8
  state['diff_pixels']=x;state['diff_target']=y
  return y
 def diff_epi(z):
  x=state['diff_pixels'];target=state['diff_target']
  assert x is not None and target is not None and torch.equal(z,target.transpose(0,1))
  score=epi.epiplexity(target.reshape(-1,8).float(),x.reshape(-1,3,112,112).float(),diff_reservoir).float()
  assert torch.isfinite(score) and state['sd0']>0
  module.log(f'{stage}/diff_epi_score',score.detach(),on_step=train,on_epoch=True,sync_dist=True)
  return -(.1/float(cfg.loss.weights.sigreg_diff_image))*score/state['sd0']
 module.model.encode=checked_encode;module.model.encode_diff=checked_diff;module.sigreg.forward=diff_epi
 try:
  output=epi.frame_epi_forward(module,batch,stage,cfg)
  assert torch.isfinite(output['loss']).all() and state['diff_target'] is not None
  if capture:
   row={'step':state['steps'],'global_step':int(module.global_step),'clean_sha256':sha(batch['pixels']),'wood_sha256':sha(state['encoded_wood']),
        'episode_sha256':sha(batch['episode_idx']),'action_sha256':sha(batch['action']),
        'diff_input_sha256':sha(state['diff_pixels']),'diff_input_shape':list(state['diff_pixels'].shape),
        'diff_target_shape':list(state['diff_target'].shape),'diff_input_matches_encoder':True,'target_matches_encoder':True,
        'frame_observer_matches_encoder':True,'loss_diff_epi_weighted':float((cfg.loss.weights.sigreg_diff_image*output['loss_sigreg_diff_image']).detach()),
        'loss_frame_epi_weighted':float((cfg.loss.weights.sigreg*output['loss_sigreg_z']).detach()),
        'loss_diff_prediction_weighted':float((cfg.loss.weights.diff_image_latent_prediction*output['loss_diff_image_latent_prediction']).detach())}
   if state['steps']<3:
    dp=list(module.model.diff_encoder.parameters());fp=list(module.model.encoder.parameters())
    row['diff_epi_grad_on_diff_encoder']=getnorm(cfg.loss.weights.sigreg_diff_image*output['loss_sigreg_diff_image'],dp)
    row['diff_prediction_grad_on_diff_encoder']=getnorm(cfg.loss.weights.diff_image_latent_prediction*output['loss_diff_image_latent_prediction'],dp)
    row['frame_epi_grad_on_frame_encoder']=getnorm(cfg.loss.weights.sigreg*output['loss_sigreg_z'],fp)
    row['frame_prediction_grad_on_frame_encoder']=getnorm(cfg.loss.weights.prediction*output['loss_prediction'],fp)
   state['rows'].append(row);print('FULL_EPI_BATCH',json.dumps(row),flush=True)
  if train:state['steps']+=1
  return output
 finally:
  module.model.encode=oldenc;module.model.encode_diff=olddiff;module.sigreg.forward=oldsig
  state.update(diff_pixels=None,diff_target=None,encoded_wood=None)

def full_fit(trainer,module,*args,**kwargs):
 loader=kwargs['datamodule'].train;module.model.cuda().train();it=iter(loader);fs=[];ds=[];rows=[]
 with torch.no_grad():
  for i in range(4):
   batch=next(it);batch={k:(v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}
   batch['action']=torch.nan_to_num(batch['action'],0.0)
   batch['pixels']=author.add_static_episode_wood_torch(batch['pixels'],batch.get('episode_idx',batch.get('ep_idx')),module.cfg.wood)
   batch['return_attention']=False
   with torch.autocast('cuda',torch.bfloat16):
    z=module.model.encode(batch)['emb'].float()
    f=epi.epiplexity(z.reshape(-1,z.size(-1)),batch['pixels'].reshape(-1,*batch['pixels'].shape[2:]).float(),epi.reservoir)
    # Restore buffers and RNG after the extra difference pass so the original frame-Epi initialization is preserved.
    buffers={k:v.detach().clone() for k,v in module.model.named_buffers()}
    cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all()
    x=delta(batch['pixels'],module.cfg);d=module.model.encode_diff(x)
    assert tuple(x.shape[-3:])==(3,112,112) and d.shape[-1]==8
    s=epi.epiplexity(d.reshape(-1,8).float(),x.reshape(-1,3,112,112).float(),diff_reservoir)
    for k,v in module.model.named_buffers():v.copy_(buffers[k])
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(gpu_rng)
   fs.append(float(f));ds.append(float(s));rows.append({'batch':i,'wood_sha256':sha(batch['pixels']),'diff_sha256':sha(x),'diff_shape':list(x.shape),'target_shape':list(d.shape),'frame_score':float(f),'diff_score':float(s)})
 epi.state['s0']=float(np.mean(fs));state['sd0']=float(np.mean(ds))
 assert np.isfinite(epi.state['s0']) and epi.state['s0']>0 and np.isfinite(state['sd0']) and state['sd0']>0
 cal={'beta_z':.1,'beta_d':.1,'S0':epi.state['s0'],'SD0':state['sd0'],'frame_scores':fs,'diff_scores':ds,'batch_count':4,'seed':3072,'frame_reservoir_seed':4000,'diff_reservoir_seed':5000,'reservoir_width':192,'rows':rows,'grouping':'pooled batch and temporal positions','note':'Difference score uses actual 8-D targets from 112px consecutive same-wood-frame differences; extra calibration pass restores model buffers and torch RNG.'}
 (Path(module.cfg.run_dir)/'full-epi-calibration.json').write_text(json.dumps(cal,indent=2)+'\n');print('FULL_EPI_CALIBRATION',json.dumps(cal),flush=True)
 del it
 result=epi.original_fit(trainer,module,*args,**kwargs)
 report={'smoke':SMOKE,'training_batches':state['steps'],'batch_sequence_sha256':state['hash'].hexdigest(),'audited_batches':state['rows']}
 (Path(module.cfg.run_dir)/'full-epi-training-audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print('FULL_EPI_TRAINING_AUDIT',json.dumps({'training_batches':state['steps'],'batch_sequence_sha256':report['batch_sequence_sha256']}),flush=True)
 return result

def main():
 global diff_reservoir
 author.z_sigreg_loss=epi.frame_sigreg_replacement;author.lejepa_forward=wrapped_forward;pl.Trainer.fit=full_fit
 random.seed(3072);np.random.seed(3072);torch.manual_seed(3072);torch.cuda.manual_seed_all(3072)
 epi.reservoir=epi.Reservoir(width=192,seed=4000).eval().cuda();diff_reservoir=epi.Reservoir(width=192,seed=5000).eval().cuda()
 overrides=['data=pusht','experiment.name=pusht_full_epi_authorwood','hardware.gpus=auto','wood.enabled=true','wood.train=true','wood.val=true','wood.eval=true','wood.white_threshold=245','wood.background_tolerance=8','loss.weights.image_reconstruction=1.0','loss.weights.pose_probe=1.0','inverse_action_raw.enabled=false','diff_image.enabled=true','loader.batch_size=64','loss.weights.prediction=1.0','diff_image.detach_z_for_prediction=false','loss.weights.sigreg=0.25','loss.weights.sigreg_diff_image=2.0','loss.weights.diff_image_latent_prediction=0.5','wood.mask_mode=white','wood.static_background_path=null']
 if SMOKE:overrides+=['+trainer.max_steps=2','+trainer.limit_val_batches=0','validation.enable_epoch_eval_placeholder=false']
 with initialize_config_dir(version_base=None,config_dir=str(repo/'config/train')):
  cfg=compose(config_name='lewm',overrides=overrides)
  assert cfg.trainer.max_epochs==10 and not cfg.resume.enabled and cfg.diff_image.enabled and int(cfg.seed)==3072
  author.run.__wrapped__(cfg)
if __name__=='__main__':main()
