"""Train frame-Epi with aligned clean observer frames and author wood encoder inputs."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import lightning as pl
import numpy as np
import torch
from hydra import compose, initialize_config_dir

repo=Path(os.environ['MOTIONJEPA_REPO']).resolve()
diag=Path(__file__).resolve().parent
sys.path[:0]=[str(diag),str(repo)]
import train as author
import frame_epi_train as epi
from wood_augmentation import IMAGENET_MEAN, IMAGENET_STD, add_static_episode_wood_torch

SMOKE=os.environ.get('SMOKE')=='1'
audit={'expected':None,'mode':None,'rows':[],'steps':0,'calibration_rows':[], 'rolling':hashlib.sha256()}

def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def install_encode_audit(module):
    original=module.model.encode
    def encode(batch,*args,**kwargs):
        if audit['expected'] is not None:
            assert torch.equal(batch['pixels'],audit['expected']), 'encoder received unexpected image'
            if audit['mode']=='training':
                assert torch.equal(epi.state['pixels'],audit['clean']), 'observer did not receive aligned clean image'
            audit['observed']=True
        return original(batch,*args,**kwargs)
    module.model.encode=encode

def grad_norm(loss,params):
    gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return float(torch.sqrt(torch.stack([g.detach().float().square().sum() for g in gs if g is not None]).sum()).cpu())

def foreground_check(clean,wood,cfg):
    mean=IMAGENET_MEAN.to(clean.device,clean.dtype).view(1,1,3,1,1)
    std=IMAGENET_STD.to(clean.device,clean.dtype).view(1,1,3,1,1)
    mask=((clean*std+mean)>=float(cfg.wood.white_threshold)/255).all(dim=2)
    diff=(clean!=wood).any(dim=2)
    assert bool((diff&mask).any()) and not bool((diff&~mask).any()), 'foreground mismatch'
    assert bool((~mask).flatten(2).any(dim=2).all()), 'empty foreground frame'
    return int((diff&mask).sum())

def paired_forward(module,batch,stage,cfg):
    train=stage in ('fit','train')
    assert author.wood_enabled(cfg,'train') and author.wood_enabled(cfg,'val')
    assert cfg.diff_image.enabled and cfg.diff_image.image_size==112 and cfg.diff_image.latent_dim==8
    assert float(cfg.loss.weights.sigreg_diff_image)==2.0 and float(cfg.loss.weights.diff_image_latent_prediction)==0.5
    clean=batch['pixels']
    if train:
        for key in ('episode_idx','action','proprio','state'):
            audit['rolling'].update(key.encode());audit['rolling'].update(batch[key].detach().contiguous().cpu().numpy().tobytes())
    capture=train and (audit['steps']<3 or audit['steps']%10000==0)
    if capture:
        wood=add_static_episode_wood_torch(clean,batch['episode_idx'],cfg.wood)
        changed=foreground_check(clean,wood,cfg)
        audit.update(expected=wood,clean=clean,mode='training',observed=False)
        row={'step':audit['steps'],'global_step':int(module.global_step),'clean_pixels_sha256':sha(clean),
             'wood_pixels_sha256':sha(wood),'episode_ids_sha256':sha(batch['episode_idx']),
             'action_sha256':sha(batch['action']),'aligned_frames':int(clean.shape[0]*clean.shape[1]),
             'changed_background_pixels':changed,'changed_foreground_pixels':0}
    epi.state.update(pixels=clean,stage=stage,module=module)
    try:
        result=epi.original_forward(module,batch,stage,cfg)
        assert torch.isfinite(result['loss']).all()
        if capture:
            assert audit['observed']
            assert 'loss_sigreg_diff_image' in result and 'loss_diff_image_latent_prediction' in result
            row.update(diff_sigreg=float(result['loss_sigreg_diff_image'].detach()),
                       diff_prediction=float(result['loss_diff_image_latent_prediction'].detach()),
                       clean_observer_and_wood_encoder_aligned=True)
            if audit['steps']<3:
                params=list(module.model.encoder.parameters())
                row['prediction_backbone_gradient_norm']=grad_norm(float(cfg.loss.weights.prediction)*result['loss_prediction'],params)
                row['weighted_epi_backbone_gradient_norm']=grad_norm(float(cfg.loss.weights.sigreg)*result['loss_sigreg_z'],params)
                row['epi_signed_weighted_loss']=float((float(cfg.loss.weights.sigreg)*result['loss_sigreg_z']).detach())
            audit['rows'].append(row)
            print('PAIRED_BATCH_AUDIT',json.dumps(row),flush=True)
        if train:audit['steps']+=1
        return result
    finally:
        epi.state.update(pixels=None,stage=None,module=None)
        audit.update(expected=None,clean=None,mode=None,observed=False)

def paired_fit(trainer,module,*args,**kwargs):
    loader=kwargs['datamodule'].train
    module.model.cuda().train();install_encode_audit(module)
    iterator=iter(loader);scores=[]
    with torch.no_grad():
        for i in range(4):
            batch=next(iterator)
            batch={k:(v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}
            batch['action']=torch.nan_to_num(batch['action'],0.0)
            clean=batch['pixels'];wood=add_static_episode_wood_torch(clean,batch['episode_idx'],module.cfg.wood)
            changed=foreground_check(clean,wood,module.cfg)
            model_batch=dict(batch,pixels=wood,return_attention=False)
            audit.update(expected=wood,clean=clean,mode='calibration',observed=False)
            with torch.autocast('cuda',torch.bfloat16):
                emb=module.model.encode(model_batch)['emb'].float()
                score=epi.epiplexity(emb.reshape(-1,emb.size(-1)),clean.reshape(-1,*clean.shape[2:]).float(),epi.reservoir)
            assert audit['observed']
            scores.append(float(score))
            audit['calibration_rows'].append({'batch':i,'clean_pixels_sha256':sha(clean),'wood_pixels_sha256':sha(wood),
                'episode_ids_sha256':sha(batch['episode_idx']),'score':float(score),'aligned_frames':int(clean.shape[0]*clean.shape[1]),
                'changed_background_pixels':changed,'changed_foreground_pixels':0})
            audit.update(expected=None,clean=None,mode=None,observed=False)
    epi.state['s0']=float(np.mean(scores))
    assert np.isfinite(epi.state['s0']) and epi.state['s0']>0
    report={'beta_z':epi.beta,'reservoir_seed':4000,'reservoir_width':192,'S0':epi.state['s0'],
            'calibration_batch_scores':scores,'calibration_rows':audit['calibration_rows'],
            'batch_count':4,'seed':3072,'encoder_input':'author wood','observer_input':'aligned clean frames',
            'note':'Original four-batch BF16 calibration procedure with the proposed encoder/observer pairing.'}
    path=Path(module.cfg.run_dir)/'frame-epi-calibration.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print('PAIRED_CALIBRATION',json.dumps(report),flush=True)
    del iterator
    result=epi.original_fit(trainer,module,*args,**kwargs)
    report={'smoke':SMOKE,'training_batches':audit['steps'],'batch_sequence_sha256':audit['rolling'].hexdigest(),
            'audited_batches':audit['rows'],'calibration':str(path),
            'note':'Observer received clean pixels. Encoder, dynamics and difference branch received author wood inputs.'}
    (Path(module.cfg.run_dir)/'paired-training-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PAIRED_TRAINING_AUDIT',json.dumps({'smoke':SMOKE,'training_batches':audit['steps'],'batch_sequence_sha256':audit['rolling'].hexdigest()}),flush=True)
    return result

def main():
    author.z_sigreg_loss=epi.frame_sigreg_replacement
    author.lejepa_forward=paired_forward
    pl.Trainer.fit=paired_fit
    random.seed(3072);np.random.seed(3072);torch.manual_seed(3072);torch.cuda.manual_seed_all(3072)
    epi.reservoir=epi.Reservoir(width=192,seed=4000).eval().cuda()
    overrides=['data=pusht','experiment.name=pusht_clean_observer_from_init','hardware.gpus=auto',
        'wood.enabled=true','wood.train=true','wood.val=true','wood.eval=true',
        'wood.white_threshold=245','wood.background_tolerance=8',
        'loss.weights.image_reconstruction=1.0','loss.weights.pose_probe=1.0',
        'inverse_action_raw.enabled=false','diff_image.enabled=true','loader.batch_size=64',
        'loss.weights.prediction=1.0','diff_image.detach_z_for_prediction=false',
        'loss.weights.sigreg=0.25','loss.weights.sigreg_diff_image=2.0',
        'loss.weights.diff_image_latent_prediction=0.5','wood.mask_mode=white','wood.static_background_path=null']
    if SMOKE:overrides+=['+trainer.max_steps=2','+trainer.limit_val_batches=0','validation.enable_epoch_eval_placeholder=false']
    with initialize_config_dir(version_base=None,config_dir=str(repo/'config/train')):
        cfg=compose(config_name='lewm',overrides=overrides)
        assert cfg.trainer.max_epochs==10 and not cfg.resume.enabled and cfg.diff_image.enabled
        assert cfg.diff_image.image_size==112 and cfg.diff_image.latent_dim==8
        assert cfg.model.projector._target_=='module.MLP' and int(cfg.seed)==3072
        author.run.__wrapped__(cfg)

if __name__=='__main__':main()
