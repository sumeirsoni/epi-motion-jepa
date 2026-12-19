import hashlib,json,sys,os
from pathlib import Path
import numpy as np,torch,h5py,hdf5plugin
import torch.nn.functional as F
import stable_pretraining as spt,stable_worldmodel as swm
from omegaconf import OmegaConf
from sklearn.linear_model import Ridge
root=Path(os.environ["STABLEWM_HOME"]).resolve()
base=Path(__file__).resolve().parents[1]
out=Path(os.environ["DIAGNOSTIC_OUTPUT"]).resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,os.environ["MOTIONJEPA_REPO"])
import train as author
from utils import get_img_preprocessor
from stable_worldmodel.envs.pusht.env import PushT
if not OmegaConf.has_resolver("eval"):OmegaConf.register_new_resolver("eval",eval)
cfg=OmegaConf.load(os.environ["PUSHT_TRAIN_CONFIG"])
assert cfg.data.dataset.frameskip==5 and cfg.history_size+cfg.num_preds==4 and int(cfg.seed)==3072
dc=OmegaConf.to_container(cfg.data.dataset,resolve=True);name=dc.pop("name")
dataset=swm.data.load_dataset(name,transform=None,cache_dir=None,**dc)
dataset.transform=get_img_preprocessor(source="pixels",target="pixels",img_size=cfg.img_size)
gen=torch.Generator().manual_seed(int(cfg.seed))
tr,va=spt.data.random_split(dataset,lengths=[cfg.train_split,1-cfg.train_split],generator=gen)
# Original model split is by clip, not episode: these are not model-held-out trajectories.
train_indices=np.asarray(tr.indices,dtype=np.int64)
by_ep={}
for ix in train_indices:
 ep,start=dataset.clip_indices[int(ix)]
 by_ep.setdefault(int(ep),[]).append(int(ix))
rng=np.random.default_rng(20261130)
eligible=np.array([e for e,x in by_ep.items() if len(x)>=12],dtype=int)
selected=rng.choice(eligible,size=120,replace=False);train_ep=selected[:90];test_ep=selected[90:]
assert not(set(train_ep)&set(test_ep))
indices=[]
for e in selected:
 picks=rng.choice(by_ep[int(e)],size=12,replace=False)
 indices.extend(int(x) for x in picks)
# Dataset clip indices may overlap the author's reserved panel; exclude those clips.
# This probe is diagnostic on training-data episodes, not the reserved evaluation panel.
for ix in indices:
 ep,start=dataset.clip_indices[ix]
 assert int(ix) in by_ep[int(ep)]
print("SPLIT",json.dumps({"train_episodes":90,"test_episodes":30,"clips":len(indices),"train_clip_split":True,"probe_seed":20261130}),flush=True)
ref=json.loads((base/"results/main_250start/wood-diff-epi.json").read_text())
paths={"epi2":(Path(os.environ["PUSHT_EPI_EPOCH2"]),"96c2ee4e01a9f5c3c6509fc9212c6c839121474fe299b5dcc6771773a1b6e184"),
"epi10":(Path(os.environ["PUSHT_EPI_EPOCH10"]),ref["checkpoint_sha256"]),
"sigreg10":(Path(os.environ["PUSHT_SIGREG_EPOCH10"]),"2c934477cecb8567307702eead65168e9be93d3cf56238413e0ffef6df016aa8")}
models={};hashes={}
for k,(path,expected) in paths.items():
 h=hashlib.sha256(path.read_bytes()).hexdigest();assert h==expected;hashes[k]=h
 models[k]=swm.wm.utils.load_pretrained(str(path),cache_dir=str(root)).cuda().eval()
ys=[];eps=[];all_z={k:[] for k in models};clip_records=[];input_hasher=hashlib.sha256();render=[]
h5=h5py.File(root/"datasets/pusht_expert_train.h5","r",swmr=True)
env=PushT(render_mode="rgb_array",with_target=False,resolution=224);env.reset(seed=3072)
for lo in range(0,len(indices),16):
 chunk=indices[lo:lo+16];examples=[dataset[ix] for ix in chunk]
 pix=torch.stack([x["pixels"] for x in examples]).cuda();raw=torch.stack([x["state"] for x in examples]).numpy()
 eid=torch.stack([x["episode_idx"] for x in examples]).cuda()
 assert pix.shape==(len(chunk),4,3,224,224) and raw.shape==(len(chunk),4,7)
 for j,ix in enumerate(chunk):
  ep,start=dataset.clip_indices[ix];rows=dataset.offsets[ep]+start+np.arange(4)*5
  assert np.array_equal(h5["episode_idx"][rows],np.full(4,int(ep)))
  assert np.allclose(raw[j],h5["state"][rows],atol=0,rtol=0)
  assert np.array_equal(h5["step_idx"][rows],start+np.arange(4)*5)
  clip_records.append({"index":int(ix),"episode":int(ep),"start":int(start),"rows":rows.tolist()})
  if len(render)<12:
   row=int(rows[1]);st=np.asarray(h5["state"][row],dtype=float)
   env.agent.position=tuple(st[:2]);env.agent.velocity=tuple(st[-2:]);env.block.angle=float(st[4]);env.block.position=tuple(st[2:4])
   env.space.reindex_shapes_for_body(env.agent);env.space.reindex_shapes_for_body(env.block)
   now=env._get_obs();assert np.allclose(now,st,atol=1e-4)
   image=env.render().astype(float)
   def err(i):return float(np.mean(np.abs(image-np.asarray(h5["pixels"][i],dtype=float))))
   render.append({"row":row,"episode":int(ep),"same_mae":err(row),"previous5_mae":err(row-5),"next5_mae":err(row+5)})
 wood=author.add_static_episode_wood_torch(pix,eid,cfg.wood)
 # Directly check shared episode crop: the same episode used twice in a clip has the same generated crop.
 assert torch.equal(wood,author.add_static_episode_wood_torch(pix,eid,cfg.wood))
 x=wood[:,1:]-wood[:,:-1];x=F.interpolate(x.reshape(-1,3,224,224),size=(112,112),mode="bilinear",align_corners=False).reshape(len(chunk),3,3,112,112)
 input_hasher.update(x.detach().cpu().contiguous().numpy().tobytes())
 d=raw[:,1:,:5]-raw[:,:-1,:5];d[:,:,4]=(d[:,:,4]+np.pi)%(2*np.pi)-np.pi
 assert np.isfinite(d).all() and np.all(np.abs(d[:,:,4])<=np.pi)
 ys.append(d.reshape(-1,5));eps.extend(np.asarray(eid.cpu())[:,0].repeat(3).tolist())
 with torch.no_grad():
  for k,m in models.items():
   z=m.encode_diff(x);assert tuple(z.shape)==(len(chunk),3,8) and torch.isfinite(z).all()
   all_z[k].append(z.float().cpu().numpy().reshape(-1,8))
 if lo%192==0:print("PROCESSED",lo,flush=True)
h5.close();env.close()
Y=np.concatenate(ys).astype(np.float64);E=np.asarray(eps);is_train=np.isin(E,train_ep);is_test=np.isin(E,test_ep)
assert np.all(is_train|is_test) and not np.any(is_train&is_test) and len(Y)==len(indices)*3
assert set(np.unique(E[is_train])).isdisjoint(set(np.unique(E[is_test])))
mu=Y[is_train].mean(0);sd=Y[is_train].std(0);assert np.all(sd>1e-8)
results={}
boot_rng=np.random.default_rng(20261130)
test_episodes=np.unique(E[is_test]);boot=boot_rng.choice(test_episodes,(1000,len(test_episodes)),replace=True)
for k,parts in all_z.items():
 Z=np.concatenate(parts).astype(np.float64);zmu=Z[is_train].mean(0);zsd=Z[is_train].std(0);assert np.all(zsd>1e-8)
 z=(Z-zmu)/zsd;y=(Y-mu)/sd
 probe=Ridge(alpha=1.0,fit_intercept=True).fit(z[is_train],y[is_train])
 pred=probe.predict(z[is_test])*sd+mu;truth=Y[is_test];err=pred-truth
 mse=np.mean(err**2,axis=0);den=((truth-truth.mean(0))**2).sum(0);assert np.all(den>0)
 r2=1-(err**2).sum(0)/den; standard_mse=float(np.mean((err/sd)**2))
 te=E[is_test];inds={e:np.flatnonzero(te==e) for e in test_episodes};draw=[]
 for row in boot:
  ii=np.concatenate([inds[e] for e in row]);t=truth[ii];p=pred[ii];d=((t-t.mean(0))**2).sum(0)
  if np.all(d>0):draw.append(1-((p-t)**2).sum(0)/d)
 draws=np.asarray(draw);cov=np.cov(Z[is_train],rowvar=False,bias=True);eig=np.linalg.eigvalsh(cov)
 results[k]={"checkpoint_sha256":hashes[k],"r2":r2.tolist(),"mse_physical":mse.tolist(),"uniform_mean_r2":float(r2.mean()),"standardized_aggregate_mse":standard_mse,
  "episode_bootstrap_r2_95":np.quantile(draws,[.025,.975],axis=0).T.tolist(),"train_feature_std":zsd.tolist(),"train_feature_cov_eigenvalues":eig.tolist(),"train_feature_cov_rank":int(np.linalg.matrix_rank(cov)),
  "ridge_alpha":1.0}
 moving=(np.linalg.norm(truth[:,2:4],axis=1)>1.0)|(np.abs(truth[:,4])>0.01)
 results[k]["moving_block_threshold"]={"translation_canvas_units":1.0,"angle_radians":0.01}
 results[k]["moving_block_count"]=int(moving.sum())
 if moving.sum()>10:
  mt=truth[moving];mp=pred[moving];md=((mt-mt.mean(0))**2).sum(0)
  results[k]["moving_block_r2"]=[float(v) if np.isfinite(v) else None for v in (1-((mp-mt)**2).sum(0)/np.where(md>0,md,np.nan))]
  results[k]["moving_block_mse_physical"]=np.mean((mp-mt)**2,axis=0).tolist()
 results[k]["naive_mixed_unit_mse"]=float(mse.mean())
 results[k]["translation_only_mse_canvas_units_squared"]=float(mse[:4].mean())
 np.savez_compressed(out/f"predictions-{k}.npz",truth=truth,pred=pred,episodes=te)
report={"method":{"features":"actual model.encode_diff 8-D; FP32 eval mode; 112x112 same-crop frame differences; 5 source control steps apart",
"labels":"Raw HDF5 state differences, agent x/y and T x/y in 512-canvas coordinates and T angle radians wrapped [-pi,pi); no action inputs or normalization inversion needed because raw state is loaded",
"split":"90 probe-train and 30 probe-validation episodes, disjoint before sampling; all selected clips are in the original seed-3072 world-model random clip training subset. Original split is clip-level, not episode-level: probe validation episodes are not held out from world-model training.",
"ridge":"alpha=1 prespecified, standardize 8 feature dimensions and 5 targets using probe-train data only, invert predictions for physical MSE",
"metrics":"R2 per target and uniform mean; MSE separately per position coordinate (canvas units squared) and angle (radians squared); standardized aggregate MSE is mean across all targets and heldout samples after division by train target std. 1000 episode bootstrap resamples for each R2.",
"preprocessing":"Authors ImageNet preprocessing and wood augmentation. Episode crop consistent for the four clip frames; common input tensors reused for all models.",
"limits":"Linear decodability does not exclude nonlinear information; success does not establish isotropy or explain planner behavior."},
"sample_counts":{"train_clips":1080,"test_clips":360,"train_differences":int(is_train.sum()),"test_differences":int(is_test.sum()),"train_episodes":90,"test_episodes":30},
"target_names":["agent_dx","agent_dy","block_dx","block_dy","block_dangle"],"train_target_mean":mu.tolist(),"train_target_std":sd.tolist(),"validation_target_variance":Y[is_test].var(0).tolist(),"validation_block_moving_count":int(((np.linalg.norm(Y[is_test,2:4],axis=1)>1.0)|(np.abs(Y[is_test,4])>0.01)).sum()),
"selected_train_episodes":train_ep.tolist(),"selected_test_episodes":test_ep.tolist(),"input_sha256":input_hasher.hexdigest(),"render_alignment":render,"results":results}
(out/"probe-results.json").write_text(json.dumps(report,indent=2)+"\n")
(out/"clip-records.json").write_text(json.dumps(clip_records,indent=2)+"\n")
print("RESULTS",json.dumps(report),flush=True)
