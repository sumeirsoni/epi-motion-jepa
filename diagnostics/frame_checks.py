import os,sys,json,hashlib
from pathlib import Path
import numpy as np,torch,h5py,hdf5plugin
import torch.nn.functional as F
import stable_pretraining as spt, stable_worldmodel as swm
from omegaconf import OmegaConf
from sklearn.linear_model import Ridge
root=Path(os.environ["STABLEWM_HOME"]).resolve()
base=Path(__file__).resolve().parents[1]
out=Path(os.environ["DIAGNOSTIC_OUTPUT"]).resolve();out.mkdir(parents=True,exist_ok=True)
prior=base/"results/diagnostics"
sys.path.insert(0,os.environ["MOTIONJEPA_REPO"])
import train as author
from utils import get_img_preprocessor,get_column_normalizer
if not OmegaConf.has_resolver('eval'):OmegaConf.register_new_resolver('eval',eval)
cfg=OmegaConf.load(os.environ["PUSHT_TRAIN_CONFIG"]);dc=OmegaConf.to_container(cfg.data.dataset,resolve=True);name=dc.pop('name');ds=swm.data.load_dataset(name,transform=None,cache_dir=None,**dc)
ds.transform=spt.data.transforms.Compose(*[get_img_preprocessor(source='pixels',target='pixels',img_size=cfg.img_size)]+[get_column_normalizer(ds,c,c) for c in ('action','proprio','state')])
records=json.loads((prior/'clip-records.json').read_text());meta=json.loads((prior/'probe-results.json').read_text());train_ep=set(meta['selected_train_episodes']);val_ep=set(meta['selected_test_episodes']);assert len(train_ep)==90 and len(val_ep)==30 and not train_ep&val_ep
paths={'epi':(Path(os.environ["PUSHT_EPI_EPOCH10"]),'8f25605b3af60d3e1fd4d9f601d07d456c126d74d0341da5dbbda0e6e23d65dc'),'sigreg':(Path(os.environ["PUSHT_SIGREG_EPOCH10"]),'2c934477cecb8567307702eead65168e9be93d3cf56238413e0ffef6df016aa8')};models={}
for k,(p,h) in paths.items():
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h;models[k]=swm.wm.utils.load_pretrained(str(p),cache_dir=str(root)).cuda().eval()
h5=h5py.File(root/'datasets/pusht_expert_train.h5','r',swmr=True); feats={k:[] for k in models};labels=[];eps=[];swap={k:[] for k in models}
for lo in range(0,len(records),16):
 chunk=records[lo:lo+16];ex=[ds[r['index']] for r in chunk];pix=torch.stack([v['pixels'] for v in ex]).cuda();eid=torch.stack([v['episode_idx'] for v in ex]).cuda();acts=torch.stack([v['action'] for v in ex]).cuda();wood=author.add_static_episode_wood_torch(pix,eid,cfg.wood)
 raw=np.stack([np.asarray(h5['state'][r['rows']],dtype=np.float64) for r in chunk]);target=np.concatenate([raw[:,:,:4],np.cos(raw[:,:,4:5]),np.sin(raw[:,:,4:5])],axis=-1)
 labels.append(target.reshape(-1,6));eps.extend(np.asarray(eid.cpu())[:,0].repeat(4).tolist())
 with torch.no_grad():
  for k,m in models.items():
   z=m.encode({'pixels':wood,'action':torch.nan_to_num(acts,0.)})['emb'];feats[k].append(z.float().cpu().numpy().reshape(-1,z.shape[-1]))
  if all(r['episode'] in val_ep for r in chunk):
   ids=eid+1000000;other=author.add_static_episode_wood_torch(pix,ids,cfg.wood)
   mean=torch.tensor([.485,.456,.406],device=pix.device).view(1,1,3,1,1);std=torch.tensor([.229,.224,.225],device=pix.device).view(1,1,3,1,1);bg=((pix*std+mean)>=float(cfg.wood.white_threshold)/255).all(2);assert not bool(((wood!=other).any(2)&~bg).any())
   for k,m in models.items():
    a=m.encode({'pixels':wood,'action':torch.nan_to_num(acts,0.)})['emb'].float();b=m.encode({'pixels':other,'action':torch.nan_to_num(acts,0.)})['emb'].float();swap[k].append(torch.stack([(b-a).norm(dim=-1)/a.norm(dim=-1).clamp_min(1e-12),F.cosine_similarity(a,b,dim=-1)],-1).cpu().numpy().reshape(-1,2))
 if lo%192==0:print('FRAME',lo,flush=True)
Y=np.concatenate(labels);E=np.asarray(eps);tr=np.isin(E,list(train_ep));te=np.isin(E,list(val_ep));assert tr.sum()==4320 and te.sum()==1440
result={'method':{'split':'same prior 90/30 probe episodes, model training overlap possible','ridge':'alpha 1, feature and target scaling from train only','positions':'512 canvas units','rollout':'FP32 eval mode, history 3, five source frames per step; MSE normalized by held-out true embedding variance around its mean','crop_swap':'same frames, changed episode crop ID; mask-verified unchanged foreground'},'probe':{},'crop_swap':{},'rollout':{}}
for k in models:
 Z=np.concatenate(feats[k]).astype(float);mu=Z[tr].mean(0);sd=np.maximum(Z[tr].std(0),1e-8);ym=Y[tr].mean(0);ys=np.maximum(Y[tr].std(0),1e-8);p=Ridge(alpha=1).fit((Z[tr]-mu)/sd,(Y[tr]-ym)/ys);pred=p.predict((Z[te]-mu)/sd)*ys+ym;err=(pred-Y[te])**2;den=((Y[te]-Y[te].mean(0))**2).sum(0);result['probe'][k]={'r2':(1-err.sum(0)/den).tolist(),'mse':err.mean(0).tolist(),'n_frames':int(te.sum())};s=np.concatenate(swap[k]);result['crop_swap'][k]={'n':len(s),'relative_l2_mean':float(s[:,0].mean()),'cosine_mean':float(s[:,1].mean()),'relative_l2_median':float(np.median(s[:,0]))}
# Select exactly the same saved validation starts, retaining only those with 13 valid strided frames.
dc['num_steps']=13;longds=swm.data.load_dataset(name,transform=None,cache_dir=None,**dc);longds.transform=spt.data.transforms.Compose(*[get_img_preprocessor(source='pixels',target='pixels',img_size=cfg.img_size)]+[get_column_normalizer(longds,c,c) for c in ('action','proprio','state')])
wanted={(r['episode'],r['start']) for r in records if r['episode'] in val_ep};idx=[i for i,(e,s) in enumerate(longds.clip_indices) if (int(e),int(s)) in wanted];print('ROLLOUT_CLIPS',len(idx),flush=True);assert len(idx)>0
roll={k:{str(h):{'sq':[],'base_sq':[],'cos':[],'truth':[]} for h in (1,5,10)} for k in models}
for lo in range(0,len(idx),8):
 ex=[longds[i] for i in idx[lo:lo+8]];pix=torch.stack([v['pixels'] for v in ex]).cuda();eid=torch.stack([v['episode_idx'] for v in ex]).cuda();action=torch.nan_to_num(torch.stack([v['action'] for v in ex]).cuda(),0.);wood=author.add_static_episode_wood_torch(pix,eid,cfg.wood)
 with torch.no_grad():
  for k,m in models.items():
   enc=m.encode({'pixels':wood,'action':action});truth=enc['emb'].float();act=enc['act_emb'];pred=truth[:,:3]
   for h in range(1,11):
    nxt=m.predict(pred[:,-3:],act[:,h-1:h+2])[:,-1:].float();pred=torch.cat([pred,nxt],1)
    if h in (1,5,10):
     t=truth[:,2+h];p=pred[:,-1];persist=truth[:,2];r=roll[k][str(h)];r['sq'].append((p-t).square().cpu().numpy());r['base_sq'].append((persist-t).square().cpu().numpy());r['cos'].append(F.cosine_similarity(p,t,dim=-1).cpu().numpy());r['truth'].append(t.cpu().numpy())
 if lo%64==0:print('ROLLOUT',lo,flush=True)
for k in models:
 for h,r in roll[k].items():
  sq=np.concatenate(r['sq']);bs=np.concatenate(r['base_sq']);t=np.concatenate(r['truth']);cos=np.concatenate(r['cos']);v=float(t.var(axis=0).mean());assert v>0
  result['rollout'].setdefault(k,{})[h]={'n':len(t),'raw_mse':float(sq.mean()),'variance_normalized_mse':float(sq.mean()/v),'persistence_mse':float(bs.mean()),'persistence_variance_normalized_mse':float(bs.mean()/v),'cosine':float(cos.mean()),'target_variance':v}
result['rollout_clips']=len(idx);(out/'frame-checks.json').write_text(json.dumps(result,indent=2)+'\n');print('DONE',json.dumps(result),flush=True)
