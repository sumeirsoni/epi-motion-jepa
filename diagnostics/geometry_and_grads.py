import os
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
import stable_worldmodel as swm
root=Path(os.environ["STABLEWM_HOME"]).resolve()
base=Path(__file__).resolve().parents[1]
out=Path(os.environ["DIAGNOSTIC_OUTPUT"]).resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,os.environ["MOTIONJEPA_REPO"])
import train as author
if not OmegaConf.has_resolver("eval"):OmegaConf.register_new_resolver("eval",eval)
cfg=OmegaConf.load(os.environ["PUSHT_TRAIN_CONFIG"])
ckpts={k:(Path(v),None) for k,v in json.loads(os.environ["PUSHT_GEOMETRY_CHECKPOINTS"]).items()}
src=torch.load(os.environ["PUSHT_FIXED_BATCHES"],map_location="cpu",weights_only=False)
inputs=[]
for bi,b in enumerate(src):
 p=b["pixels"].cuda();ids=b["episode_idx"].cuda()
 for condition in ("clean","wood"):
  q=p if condition=="clean" else author.add_static_episode_wood_torch(p,ids,cfg.wood)
  x=q[:,1:]-q[:,:-1];shape=x.shape
  x=F.interpolate(x.reshape(-1,*shape[-3:]),size=(112,112),mode="bilinear",align_corners=False).reshape(*shape[:-2],112,112).contiguous()
  assert tuple(x.shape)==(64,3,3,112,112) and torch.isfinite(x).all()
  inputs.append((bi,condition,x,hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()))
results={}
for label,(path,expected) in ckpts.items():
 digest=hashlib.sha256(path.read_bytes()).hexdigest();assert expected is None or digest==expected,(label,digest,expected)
 model=swm.wm.utils.load_pretrained(str(path),cache_dir=str(root)).cuda().eval()
 rows=[]
 with torch.no_grad():
  for bi,condition,x,sha in inputs:
   z=model.encode_diff(x).float();assert tuple(z.shape)==(64,3,8) and torch.isfinite(z).all()
   z=z.reshape(-1,8).double();n=z.shape[0];mean=z.mean(0);centered=z-mean
   std=centered.square().mean(0).sqrt();cov=centered.T@centered/n
   eig=torch.linalg.eigvalsh(cov).clamp_min(0);total=eig.sum()
   if total>0:
    prob=eig/total;nonzero=prob[prob>0];rank=float(torch.exp(-(nonzero*nonzero.log()).sum()))
   else:rank=None
   norms=z.norm(dim=1);good=norms>1e-12;k=int(good.sum());cos=None
   if k>1:
    u=z[good]/norms[good,None];cos=float(((u.sum(0).square().sum()-k)/(k*(k-1))).cpu())
   rows.append({"batch":bi,"condition":condition,"input_sha256":sha,"sample_count":n,
    "coordinate_std":std.cpu().tolist(),"mean_coordinate_std":float(std.mean()),"min_coordinate_std":float(std.min()),"max_coordinate_std":float(std.max()),
    "mean_embedding_norm":float(norms.mean()),"mean_vector_norm":float(mean.norm()),"centered_covariance_eigenvalues":eig.cpu().tolist(),
    "entropy_effective_rank":rank,"offdiagonal_cosine":cos,"cosine_valid_samples":k,"cosine_excluded_zero_norm_samples":n-k})
 results[label]={"checkpoint":str(path),"sha256":digest,"rows":rows};del model;torch.cuda.empty_cache()
doc={"method":{"inputs":"Three identical fixed training-split batches; per clip clean or authors wood with the same original episode crop held fixed across all four frames. Signed consecutive differences resized bilinearly to 112x112.",
"model":"Actual encode_diff output [64,3,8], inference/evaluation mode, FP32, identical grouping and inputs for all checkpoints.",
"grouping":"Each batch independently pools 64 clips and three temporal differences to n=192. Sample variability is reported as all three batches.",
"effective_rank":"Entropy effective rank exp(-sum p_i log p_i), p_i=lambda_i/sum(lambda), lambda_i are eigenvalues of centered 8x8 covariance with divisor n; unnormalized embeddings. Undefined if all eigenvalues zero.",
"cosine":"Mean over ordered off-diagonal pairs of uncentered embedding vectors; excludes vectors with L2 <= 1e-12 and reports their count. Undefined with fewer than two nonzero vectors.",
"interpretation":"No prespecified collapse threshold. Effective rank alone is invariant to common scaling and does not identify task-state information or prove collapse."},"models":results}
(out/"difference-embedding-geometry.json").write_text(json.dumps(doc,indent=2)+"\n")
print(json.dumps(doc,indent=2),flush=True)

# Training gradient samples come from the original graph before optimizer clipping.
if audit := os.environ.get("PUSHT_TRAIN_AUDIT"):
 rows=json.loads(Path(audit).read_text())["audited_batches"]
 metrics=[{k:v for k,v in row.items() if k=="step" or "grad" in k or "loss" in k} for row in rows]
 (out/"training-gradients.json").write_text(json.dumps(metrics,indent=2)+"\n")
