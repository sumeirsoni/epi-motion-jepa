"""External wrapper replacing only author MotionJEPA's frame SIGReg loss."""
import json, os, random, sys
from pathlib import Path
import numpy as np
import torch
import lightning as pl
from hydra import compose, initialize_config_dir

repo=Path(os.environ['MOTIONJEPA_REPO']).resolve()
epi_repo=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(repo),str(epi_repo)]
import train as author
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from losses.frame_score import Reservoir, epiplexity

beta=0.1
state={'s0':None,'pixels':None,'stage':None,'module':None,'scores':0}
reservoir=None
original_forward=author.lejepa_forward
original_sigreg=author.z_sigreg_loss
original_fit=pl.Trainer.fit

def frame_sigreg_replacement(sigreg,z,flatten_batch_time=False):
    assert state['s0'] is not None and state['pixels'] is not None
    assert not flatten_batch_time
    score=epiplexity(z.reshape(-1,z.shape[-1]).float(),state['pixels'].reshape(-1,*state['pixels'].shape[2:]).float(),reservoir).float()
    assert torch.isfinite(score), 'Nonfinite frame epiplexity'
    state['scores']+=1
    module=state['module']; stage=state['stage']; is_train=stage in ('fit','train')
    module.log(f'{stage}/frame_epi_score',score.detach(),on_step=is_train,on_epoch=True,sync_dist=True)
    module.log(f'{stage}/frame_epi_normalized',(score/state['s0']).detach(),on_step=is_train,on_epoch=True,sync_dist=True)
    # Author loss multiplies this return value by cfg.loss.weights.sigreg (0.25).
    # The result is exactly -beta * score / S0, while the difference SIGReg remains untouched.
    return -(beta/0.25) * score/state['s0']

def frame_epi_forward(self,batch,stage,cfg):
    assert float(cfg.loss.weights.sigreg)==0.25
    if cfg.diff_image.enabled:
        assert float(cfg.loss.weights.sigreg_diff_image)==2.0
        assert float(cfg.loss.weights.diff_image_latent_prediction)==0.5
    pixels=batch['pixels']
    split='train' if stage in ('fit','train') else 'val'
    if author.wood_enabled(cfg,split):
        pixels=author.add_static_episode_wood_torch(pixels,batch.get('episode_idx',batch.get('ep_idx')),cfg.wood)
    state.update(pixels=pixels,stage=stage,module=self)
    try:
        result=original_forward(self,batch,stage,cfg)
        assert torch.isfinite(result['loss']).all(), 'Nonfinite total loss'
        return result
    finally:
        state.update(pixels=None,stage=None,module=None)

def calibrated_fit(trainer,model,*args,**kwargs):
    datamodule=kwargs.get('datamodule')
    assert datamodule is not None and hasattr(datamodule,'train')
    loader=datamodule.train
    model.model.cuda().train()
    scores=[]
    iterator=iter(loader)
    with torch.no_grad():
        for _ in range(4):
            batch=next(iterator)
            batch={k:(v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k,v in batch.items()}
            batch['action']=torch.nan_to_num(batch['action'],0.0)
            batch['pixels']=author.add_static_episode_wood_torch(batch['pixels'],batch.get('episode_idx',batch.get('ep_idx')),model.cfg.wood)
            batch['return_attention']=False
            with torch.autocast('cuda',torch.bfloat16):
                emb=model.model.encode(batch)['emb'].float()
                score=epiplexity(emb.reshape(-1,emb.size(-1)),batch['pixels'].reshape(-1,*batch['pixels'].shape[2:]).float(),reservoir)
            scores.append(float(score))
    state['s0']=float(np.mean(scores))
    assert np.isfinite(state['s0']) and state['s0']>0, scores
    report={'beta_z':beta,'reservoir_seed':4000,'reservoir_width':192,'calibration_batch_scores':scores,'S0':state['s0'],'batch_count':4,'seed':3072,'note':'Author model initializer was not explicitly seeded in original baseline; this run explicitly sets global seeds. Calibration consumes four training batches before fitting, as in established EpiWM procedure.'}
    path=Path(model.cfg.run_dir)/'frame-epi-calibration.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print('FRAME_EPI_CALIBRATION',json.dumps(report),flush=True)
    del iterator
    return original_fit(trainer,model,*args,**kwargs)

def main():
    global reservoir
    author.z_sigreg_loss=frame_sigreg_replacement
    author.lejepa_forward=frame_epi_forward
    pl.Trainer.fit=calibrated_fit
    random.seed(3072);np.random.seed(3072);torch.manual_seed(3072);torch.cuda.manual_seed_all(3072)
    reservoir=Reservoir(width=192,seed=4000).eval().cuda()
    smoke=os.environ.get('FRAME_EPI_SMOKE')=='1'
    method=os.environ.get('FRAME_EPI_METHOD','frame_epi')
    assert method in ('frame_epi','epiwm')
    overrides=['data=pusht','experiment.name=pusht_frame_epi','hardware.gpus=auto','wood.enabled=true','wood.train=true','wood.val=true','wood.eval=true','wood.white_threshold=245','wood.background_tolerance=8','loss.weights.image_reconstruction=1.0','loss.weights.pose_probe=1.0','inverse_action_raw.enabled=false','diff_image.enabled=true','loader.batch_size=64','loss.weights.prediction=1.0','diff_image.detach_z_for_prediction=false','loss.weights.sigreg=0.25','loss.weights.sigreg_diff_image=2.0','loss.weights.diff_image_latent_prediction=0.5','wood.mask_mode=white','wood.static_background_path=null']
    if method == 'epiwm':
        overrides += ['experiment.name=pusht_authorwood_epiwm','diff_image.enabled=false','model.projector._target_=frame_projector.ProjectorBN']
    if smoke:
        overrides += ['+trainer.max_steps=2','+trainer.limit_val_batches=0','validation.enable_epoch_eval_placeholder=false']
    with initialize_config_dir(version_base=None,config_dir=str(repo/'config/train')):
        cfg=compose(config_name='lewm',overrides=overrides)
        assert cfg.diff_image.image_size==112 and cfg.diff_image.latent_dim==8
        assert bool(cfg.diff_image.enabled)==(method=='frame_epi')
        expected='module.MLP' if method=='frame_epi' else 'frame_projector.ProjectorBN'
        assert cfg.model.projector._target_==expected
        author.run.__wrapped__(cfg)

if __name__=='__main__':
    main()
