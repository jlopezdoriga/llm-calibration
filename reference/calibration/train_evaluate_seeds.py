# %%
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' # deterministic cuBLAS, must be set before CUDA is initialized
import numpy as np
import torch
import gc
import argparse

# %%
from functions.miscellaneousFunctions import check_dir, addEntry, set_seed, print_banner
from functions.calibrationFunctions import lexicalEquispacedCalibre
from functions.llmFunctions import tokenMaskPrediction
from models_classes.llmMeta import LLMinfo
from models_classes.llmLoader import LLMloader
from models_classes.paths import Paths
from models_classes.posthoc import postHOC, ATSHead

# %%
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
device = torch.device("cuda")

v_pth = Paths().vocab; check_dir(v_pth)
result_dir = Paths().results.replace('results','seeds nll'); check_dir(result_dir)

# %%
# Amount of training
eval_batches = 1000
train_batches = 2000 # 0 forces to run all the batches

# Configuration
use_percentile_bins = True
msk_prob = 0.15
omit_token_fragments = False

tsc_lbs = [None,'Temp','Platt','Vector','ATS','LogAdapt']
tsc_ids = {'Temp':'glb','Lexical':'lex','Platt':'plt','ATS':'ats','Vector':'vct','LogAdapt':'lad'}
# postHOC config: technique per label, learning rate (None -> postHOC default), validation spacing and batches
ph_tch = {'Temp':'TSC','Platt':'PLT','Vector':'VCT','ATS':'ATS','LogAdapt':'LAD'}
vasp = 20
vatch = 4
ds_dict = {'amz':'amz','imdb':'imdb','trivia':'trivia','amim':'imdb','amtr':'trivia'}


parser = argparse.ArgumentParser()
parser.add_argument('--md_lbl',    default='mistral', choices=['bert','distbert','roberta','gpt2','distilgpt2','llama3','mistral','qwen7b','phi4','qwen4b'])
parser.add_argument('--ds_lbl',    default='amz', choices=list(ds_dict.keys()))
parser.add_argument('--implicitT', type=int, default=0, choices=[0,1])
parser.add_argument('--deterministic', type=int, default=0, choices=[0,1])
parser.add_argument('--seedID', type=int, default=0, choices=[0,1])
args = parser.parse_args()
md_lbl, ds_lbl = args.md_lbl, args.ds_lbl
implicitT,deterministic,seedID = bool(args.implicitT),bool(args.deterministic),bool(args.seedID)

sampleC = False

train_post_vae = True
modif_str = '_VAC' if sampleC else '_VAZ'
if implicitT: modif_str = modif_str.replace('A','T')
if ds_lbl in ['amtr','amim']:
    if deterministic: raise Exception('No need to run DTZ ablation on domain shift analysis')
    ds_train = 'amz'
    train_post_hoc = (sampleC==False) and (implicitT==True)
    train_post_lad = (sampleC==False) and (implicitT==True)
else:
    ds_train = ds_lbl
    # Switches -> block posthoc and LAD for every combination but one
    # True for 1/4 cases and False for the rest
    train_post_hoc = (sampleC==False) and (implicitT==True) and (deterministic==False)
    train_post_lad = (sampleC==False) and (implicitT==True) and (deterministic==False)

# VIPER hyperparams, resolved once, before the seed loop
lrbt_id = ('ct' if implicitT else 'c') if sampleC else ('zt' if implicitT else 'z')
if deterministic:
    from models_classes.vae4llm_det import VALM
    hyper_viper = LLMinfo().det4llm[md_lbl][lrbt_id]
    vdepth = hyper_viper[1]
    modif_str = modif_str.replace('_V','_D')
else:
    from models_classes.vae4llm import VALM
    hyper_viper = LLMinfo().vae4llm[md_lbl][lrbt_id]
    vdepth = hyper_viper[2]

print_banner('SEEDS %s %s %s'%(md_lbl,ds_lbl,modif_str.replace('_','')))

if seedID:
    seeds = [4,80,500,2000,25000]
else:
    seeds = [2,75,451,1331,23312]
# seeds = [2,75,451,1331,23312,4,80,500,2000,25000]

batch_size = 4 if md_lbl in ['qwen7b','mistral','llama3','phi4','qwen4b'] else 16
model_checkpoint = LLMinfo().model_checkpoints[md_lbl]
device = device
isMLM = LLMinfo().prediction_method[md_lbl] == 'mlm'
for seed in seeds:
    print_banner('T-train eval: %s %s (seed %d)'%(md_lbl,ds_lbl,seed))
    set_seed(seed)
    # Data, model loader object
    print('Loading model and dataset')
    llmder = LLMloader(md_lbl,device=device)
    # Load data
    print('Load data')
    if ds_lbl != ds_train:
        train_dataloader,val_dataloader,_ = llmder.dataloader(ds_train,batch_size=batch_size,tvt=True,seed=seed)
        _,_,tst_dataloader = llmder.dataloader(ds_dict[ds_lbl],batch_size=batch_size,tvt=True,seed=seed)
    else:
        train_dataloader,val_dataloader,tst_dataloader = llmder.dataloader(ds_lbl,batch_size=batch_size,tvt=True,seed=seed)
    # Load model
    print('Load model')
    model,tokenizer,data_collator = llmder.model_tokenizer_collator()
    gc.collect()
    torch.cuda.empty_cache()
    # %%
    if train_post_hoc:
        ph_params = {}
        for tscaling in ph_tch.keys():
            if tscaling == 'LogAdapt': continue
            print('Train %s'%tscaling)
            set_seed(seed)
            ph_lr = 10**-(LLMinfo().posthoc[md_lbl][ph_tch[tscaling]][0])
            ph = postHOC(md_lbl,model,ds_label=ds_train,technique=ph_tch[tscaling],device=device,
                         learningrate=ph_lr,tokenizer=tokenizer).to(device)
            ph.trainloop(train_dataloader,val_dataloader,epochs=train_batches,stop_metric='ece',val_spacing=vasp,val_batches=vatch)
            ph_params[tscaling] = ph.calibParams()
            del ph; gc.collect(); torch.cuda.empty_cache()
        t_glob,t_platt,t_vec,t_ats = ph_params['Temp'],ph_params['Platt'],ph_params['Vector'],ph_params['ATS']

        # %%
        print('Evaluation of post-hoc methods')
        model.eval()
        for tscaling in tsc_lbs:
            if tscaling == 'LogAdapt': continue
            print('\t',md_lbl,ds_lbl,tscaling)
            if isMLM:
                pth = result_dir + 'lexCalEqSpaced mdl_%s dt_%s bn_%d bsz_%d bin_%s pmsk_%02d tkfr_%s.pkl'%(md_lbl,ds_lbl,eval_batches,batch_size,['lnr','prc'][use_percentile_bins],100*msk_prob,['keep','omit'][omit_token_fragments])
            else: # No masking ratio
                pth = result_dir + 'lexCalEqSpaced mdl_%s dt_%s bn_%d bsz_%d bin_%s tkfr_%s.pkl'%(md_lbl,ds_lbl,eval_batches,batch_size,['lnr','prc'][use_percentile_bins],['keep','omit'][omit_token_fragments])
            
            # Apply T-scaling
            temperature_scaling = None
            ats = None
            if tscaling is not None:
                pth = pth.replace('.pkl',' tsc_%s.pkl'%tsc_ids[tscaling])
                if tscaling=='ATS':
                    ats = ATSHead(model.get_input_embeddings().embedding_dim).mlp
                    ats.load_state_dict(t_ats); ats = ats.to(device).to(model.dtype)
                else: temperature_scaling = ph_params[tscaling]

            # Load the lexical category of every token for each tokenizer
            lexTokenizer = torch.tensor(np.load(v_pth + '%s.npy'%model_checkpoint.replace('/','_')))
            conf,tkns,match,cosim,brier,nll = tokenMaskPrediction(model,tokenizer,tst_dataloader,eval_batches,mlm=isMLM,ats=ats,
                                                                  tmprtr=temperature_scaling,lexTokLUT=lexTokenizer,platt=tscaling=='Platt',vector=tscaling=='Vector',
                                                                  return_brier=True,return_loss=True)
            model_dic = lexicalEquispacedCalibre(tknzr=tokenizer,tkns=tkns,cnf=conf,mtch=match,csm=cosim,percentile=use_percentile_bins,device=device,nll=nll,
                                                 lexTokLUT=lexTokenizer,omit_fragments=omit_token_fragments,md_label=md_lbl,brier=brier,complete=True)
            addEntry(model_dic,'seed%d'%seed,pth)
        del ph_params,t_platt,t_vec,t_ats,ats
        print('\t -> finished evaluating post-hoc')

    ##################################################################################################################################
    #%%
    if train_post_vae:
        print('Train VIPER methods')
        # Load VAE of model
        lat_dim = model.get_input_embeddings().embedding_dim
        valm_mdl = 'vae'
        # Model
        modelV = VALM(md_lbl,model,ds_label=ds_train,latent_dim=lat_dim,tokenizer=tokenizer,v_depth=vdepth,sampleC=sampleC,
                        learningrate=10**-(hyper_viper[0]),beta=10**-(hyper_viper[1]),).to(device)
        print('\tTrain VIPER')
        modelV.trainloop(train_dataloader,val_dataloader,epochs_cal=2000,trainT=implicitT,val_spacing=vasp,val_batches=vatch)

        if not implicitT:
            print('\tTrain Tglob')
            # Same TSC training as the post-hoc baseline, stacked on VIPER
            set_seed(seed)
            ts_lr = 10**-(LLMinfo().posthoc[md_lbl][ph_tch['Temp']][0])
            modelT = postHOC(md_lbl,model,ds_label=ds_train,technique='TSC',device=device,learningrate=ts_lr,tokenizer=tokenizer,
                             calibrated=modelV).to(device)
            modelT.trainloop(train_dataloader,val_dataloader,epochs=train_batches,stop_metric='ece',val_spacing=vasp,val_batches=vatch)
            t_glob = modelT.calibParams()
            del modelT
        ##################################################################################################################################
        print('Evaluation of VIPER methods')
        # tscs = ['Temp']
        tscs = [None] if implicitT else [None,'Temp']
        for tscaling in tscs:
            print('\t',md_lbl,ds_lbl,'VIPER',tscaling)
            if isMLM:
                pth = result_dir + 'lexCalEqSpaced mdl_%s dt_%s bn_%d bsz_%d bin_%s pmsk_%02d tkfr_%s.pkl'%(md_lbl,ds_lbl,eval_batches,batch_size,['lnr','prc'][use_percentile_bins],100*msk_prob,['keep','omit'][omit_token_fragments])
            else: # No masking ratio
                pth = result_dir + 'lexCalEqSpaced mdl_%s dt_%s bn_%d bsz_%d bin_%s tkfr_%s.pkl'%(md_lbl,ds_lbl,eval_batches,batch_size,['lnr','prc'][use_percentile_bins],['keep','omit'][omit_token_fragments])
            # Apply T-scaling
            temperature_scaling = None
            if tscaling is not None:
                pth = pth.replace('.pkl',' tsc_%s.pkl'%tsc_ids[tscaling])
                pth = pth.replace('.pkl','%s.pkl'%modif_str.replace('_',''))
                if tscaling == 'Temp':
                    temperature_scaling = t_glob
            else:
                pth = pth.replace('.pkl',' tsc%s.pkl'%modif_str)
            # Load the lexical category of every token for each tokenizer
            lexTokenizer = torch.tensor(np.load(v_pth + '%s.npy'%model_checkpoint.replace('/','_')))
            conf,tkns,match,cosim,brier,nll = tokenMaskPrediction(modelV,tokenizer,tst_dataloader,eval_batches,mlm=isMLM,return_loss=True,
                                                              tmprtr=temperature_scaling,lexTokLUT=lexTokenizer,return_brier=True) 
            model_dic = lexicalEquispacedCalibre(tknzr=tokenizer,tkns=tkns,cnf=conf,mtch=match,csm=cosim,percentile=use_percentile_bins,device=device,nll=nll,
                                                 lexTokLUT=lexTokenizer,omit_fragments=omit_token_fragments,md_label=md_lbl,brier=brier,complete=True)
            addEntry(model_dic,'seed%d'%seed,pth)
        del modelV
        print('\t -> finished evaluating VAE')

    if train_post_lad:
        print('Training LogitAdapter methods')
        # Load VAE of model
        lad_lr = 10**-(LLMinfo().posthoc[md_lbl]['LAD'][0])
        lad_dp = LLMinfo().posthoc[md_lbl]['LAD'][1]
        # Same parameter budget as VIPER (current vdepth/sampleC config)
        modelV = postHOC(md_lbl,model,ds_label=ds_train,technique='LAD',device=device,learningrate=lad_lr,tokenizer=tokenizer,
                         lad_hidden=lad_dp).to(device)
        print('\tTrain LAD')
        modelV.trainloop(train_dataloader,val_dataloader,epochs=2000,stop_metric='ece',val_spacing=vasp,val_batches=vatch)

        print('\tTrain Tglob')
        # Same TSC training as the post-hoc baseline, stacked on LAD
        set_seed(seed)
        ts_lr = 10**-(LLMinfo().posthoc[md_lbl][ph_tch['Temp']][0])
        modelT = postHOC(md_lbl,model,ds_label=ds_train,technique='TSC',device=device,learningrate=ts_lr,tokenizer=tokenizer,
                         calibrated=modelV).to(device)
        modelT.trainloop(train_dataloader,val_dataloader,epochs=train_batches,stop_metric='ece',val_spacing=vasp,val_batches=vatch)
        t_glob = modelT.calibParams()
        del modelT
        ##################################################################################################################################
        print('Evaluation of LogitAdapter method')
        tscs = [None,'Temp']
        for tscaling in tscs:
            print('\t',md_lbl,ds_lbl,'LAD',tscaling)
            if isMLM:
                pth = result_dir + 'lexCalEqSpaced mdl_%s dt_%s bn_%d bsz_%d bin_%s pmsk_%02d tkfr_%s.pkl'%(md_lbl,ds_lbl,eval_batches,batch_size,['lnr','prc'][use_percentile_bins],100*msk_prob,['keep','omit'][omit_token_fragments])
            else: # No masking ratio
                pth = result_dir + 'lexCalEqSpaced mdl_%s dt_%s bn_%d bsz_%d bin_%s tkfr_%s.pkl'%(md_lbl,ds_lbl,eval_batches,batch_size,['lnr','prc'][use_percentile_bins],['keep','omit'][omit_token_fragments])
            # Apply T-scaling
            temperature_scaling = None
            if tscaling is not None:
                pth = pth.replace('.pkl',' tsc_%sLAD.pkl'%tsc_ids[tscaling])
                if tscaling == 'Temp':
                    temperature_scaling = t_glob
            else:
                pth = pth.replace('.pkl',' tsc_LAD.pkl')
            # Load the lexical category of every token for each tokenizer
            lexTokenizer = torch.tensor(np.load(v_pth + '%s.npy'%model_checkpoint.replace('/','_')))
            conf,tkns,match,cosim,brier,nll = tokenMaskPrediction(modelV,tokenizer,tst_dataloader,eval_batches,mlm=isMLM,return_loss=True,
                                                              tmprtr=temperature_scaling,lexTokLUT=lexTokenizer,return_brier=True)
            model_dic = lexicalEquispacedCalibre(tknzr=tokenizer,tkns=tkns,cnf=conf,mtch=match,csm=cosim,percentile=use_percentile_bins,nll=nll,
                                                 device=device,lexTokLUT=lexTokenizer,omit_fragments=omit_token_fragments,md_label=md_lbl,
                                                 brier=brier,complete=True)
            addEntry(model_dic,'seed%d'%seed,pth)
        del modelV
        print('\t -> finished evaluating LogAdapt')

    # clean memory and keep running
    del model,tokenizer,llmder
    if 'train_dataloader' in locals(): del train_dataloader
    if 'val_dataloader' in locals(): del val_dataloader
    if 'modelV' in locals(): del modelV
    
    # 2. Empty the CUDA cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        
    # 3. Garbage collect (Standard Python)
    gc.collect()

print_banner('Finished launching seeds')