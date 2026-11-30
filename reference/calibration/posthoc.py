# NEW CODE
import numpy as np
import torch
from torch import nn,optim
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup
import matplotlib.pyplot as plt
from itertools import cycle
from types import SimpleNamespace
from datetime import datetime
from functions.llmFunctions import untangle

from functions.miscellaneousFunctions import savePKL, loadPKL, aggregate
from functions.calibrationFunctions import calibre23,calibre4ECE
from models_classes.llmMeta import LLMinfo
from models_classes.vae4llm import VALM

def viperParams(model_id,emb_dim,latent_dim=None,v_depth=1,sampleC=False):
    """ Trainable parameters of VALM's encoder+decoder (VIPER), built on the meta device -> exact count, no memory used """
    ns = SimpleNamespace(model_id=model_id,emb_dim=emb_dim,lat_dim=emb_dim if latent_dim is None else latent_dim,
                         v_depth=v_depth,sampleC=sampleC,device='meta')
    with torch.device('meta'):
        VALM._stochastic_module(ns)
    return sum(p.numel() for mod in (ns.enc,ns.dec) for p in mod.parameters())

######################################################################################################
# POST-HOC HEADS: every head maps (logits, last hidden state) -> calibrated logits
######################################################################################################
class TemperatureHead(nn.Module):
    """ Global temperature scaling: logits / T """
    def __init__(self,t_init=1.):
        super(TemperatureHead,self).__init__()
        self.log_temperature = nn.Parameter(torch.log(torch.tensor([float(t_init)])))

    def forward(self,logits,hidden=None):
        return logits * torch.exp(-self.log_temperature)

class PlattHead(nn.Module):
    """ Platt scaling: W*logits + B, scalar (W,B) or one pair per vocabulary entry (vector scaling) """
    def __init__(self,voc_dim=1):
        super(PlattHead,self).__init__()
        self.W = nn.Parameter(torch.ones(voc_dim))
        self.B = nn.Parameter(torch.zeros(voc_dim))

    def forward(self,logits,hidden=None):
        return logits * self.W + self.B

class ATSHead(nn.Module):
    """ Adaptive temperature scaling: token-wise T predicted from the last hidden state """
    def __init__(self,emb_dim,hid_dim=None):
        super(ATSHead,self).__init__()
        hid_dim = emb_dim if hid_dim is None else hid_dim
        self.mlp = nn.Sequential(nn.Linear(emb_dim,hid_dim),nn.ReLU(),nn.Linear(hid_dim,1))
        # Start at T=1 so training begins from the uncalibrated model
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,logits,hidden=None):
        return logits * torch.exp(-self.mlp(hidden))

class LogitAdapterHead(nn.Module):
    """ Logit adapter (logHAD): residual MLP in logit space, logits + MLP(log_softmax(logits)) """
    def __init__(self,voc_dim,hid_dim=64):
        super(LogitAdapterHead,self).__init__()
        self.mlp = nn.Sequential(nn.Linear(voc_dim,hid_dim),nn.ReLU(),nn.Linear(hid_dim,voc_dim))
        # Start at the identity so training begins from the uncalibrated model
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,logits,hidden=None):
        # log_softmax input -> invariant to the arbitrary logit shift of each token
        return logits + self.mlp(torch.log_softmax(logits,dim=-1))

######################################################################################################
# LLM WRAPPER
######################################################################################################
class postHOC(nn.Module):
    """
    LLM wrapper to implement any of the post-hoc techniques
    technique: 'TSC' (temperature), 'PLT' (Platt), 'VCT' (vector scaling), 'ATS' (adaptive temperature),
               'LAD' (logit adapter, logHAD)
    """
    default_lr = {'TSC':1e-2,'PLT':1e-4,'VCT':1e-4,'ATS':1e-4,'LAD':1e-4}

    def __init__(self,model_id,model_llm,ds_label,technique='TSC',device=None,learningrate=None,verbose=False,
                 tokenizer=None,t_init=1.,ats_hidden=None,lad_hidden=None,lad_params=None,calibrated=None):
        super(postHOC,self).__init__()
        # Overall config
        self.model_id = model_id
        self.model = untangle(model_llm,model_id)
        self.model.config.use_cache = False
        self.tokenizer = tokenizer
        self.ddbb_id = ds_label
        self.device = device if device is not None else model_llm.device
        self.verbose = verbose
        # Architecture config
        if technique not in self.default_lr: raise Exception('Unknown post-hoc technique %s'%technique)
        self.posthoc_lbl = technique
        self.emb_dim = model_llm.get_input_embeddings().embedding_dim
        out_emb = model_llm.get_output_embeddings()
        self.voc_dim = out_emb.weight.shape[0] if out_emb is not None else model_llm.config.vocab_size
        self.t_init = t_init
        self.ats_hidden = ats_hidden
        # LAD has 2*V*h+h+V params -> if a parameter budget is given (e.g. viperParams), pick h to match it
        if lad_hidden is None:
            if lad_params is None: lad_params = viperParams(model_id,self.emb_dim,v_depth=1,sampleC=False)
            lad_hidden = max(1,int(round((lad_params-self.voc_dim)/(2*self.voc_dim+1))))
        self.lad_hidden = lad_hidden
        # Training config
        self.learning_r = self.default_lr[technique] if learningrate is None else learningrate

        # Freeze LLM (already frozen but ensure)
        for _,layer in self.model.named_children():
            for param in layer.parameters():
                param.requires_grad = False
        self.model.eval() # no dropout in the frozen LLM, only the head is trained

        # Optionally stack the head on an already trained calibrator of model_llm (VALM, postHOC) -> frozen as well
        if calibrated is not None and technique == 'ATS': raise Exception('ATS needs the hidden states, not available when stacking on a calibrator')
        self.calibrated = calibrated
        if calibrated is not None:
            for param in calibrated.parameters(): param.requires_grad = False
            calibrated.eval()

        # Build post-hoc head
        self._build_head()

        # Fix floating point precision
        self._precisions()

        # Logs
        self.metrics = ['acc','ece','nll']
        self.metric_sign = {mm:1. if mm!='acc' else -1. for mm in self.metrics} # indicate with -1 the ones that need to be maximized
        self.lgs = {'train':{mm:[] for mm in self.metrics},
                    'valid':{mm:[] for mm in self.metrics},}
        self.best = {mm:-1 for mm in ['epoch'] + self.metrics}
        self.best['model'] =  {kk:vv.cpu().clone() for kk,vv in self.state_dict().items() if kk.startswith(self.trainLayers())}
        self.trn_spcs = {'epochs':-1,'stop_function':'','memory':-1,'val_spacing':1,'val_batches':-1}

    def _build_head(self):
        """
        Builds the post-hoc module in separate function for cleaner __init__
        """
        if self.posthoc_lbl == 'TSC':
            self.head = TemperatureHead(self.t_init)
        elif self.posthoc_lbl == 'PLT':
            self.head = PlattHead(1)
        elif self.posthoc_lbl == 'VCT':
            self.head = PlattHead(self.voc_dim)
        elif self.posthoc_lbl == 'ATS':
            self.head = ATSHead(self.emb_dim,self.ats_hidden)
        elif self.posthoc_lbl == 'LAD':
            self.head = LogitAdapterHead(self.voc_dim,self.lad_hidden)
        self.head.to(self.device)

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        need_hidden = self.posthoc_lbl == 'ATS'
        # LLM is frozen -> no graph needed, gradients only flow through the head
        with torch.no_grad():
            if self.calibrated is None:
                outputs = self.model(input_ids=input_ids,attention_mask=attention_mask.to(torch.float32),output_hidden_states=need_hidden)
            else: # VALM needs the labels for the batch shape
                outputs = self.calibrated(input_ids=input_ids,attention_mask=attention_mask,labels=labels)
        logits = outputs.logits.to(torch.float32)
        hidden = outputs.hidden_states[-1].to(torch.float32) if need_hidden else None
        return SimpleNamespace(logits=self.head(logits,hidden))

    def trainConfig(self,epochs,stop_metric,memory,val_spacing,val_batches):
        # Record training specifications for later reference
        self.trn_spcs['epochs'] = epochs
        self.trn_spcs['stop_function'] = stop_metric
        self.trn_spcs['memory'] = memory
        self.trn_spcs['val_spacing'] = val_spacing
        self.trn_spcs['val_batches'] = val_batches

    def configID(self):
        ident = 'postHOC md_%s ds_%s tch_%s lr_%d'%(self.model_id,self.ddbb_id,self.posthoc_lbl,np.log10(1/self.learning_r))
        if self.posthoc_lbl == 'LAD': ident += ' hd_%d'%self.lad_hidden
        if self.trn_spcs['epochs'] != -1:
            ident += ' ep_%d stpF_%s mem_%d valSP_%d valBT_%d'%(self.trn_spcs['epochs'],self.trn_spcs['stop_function'],
                                                                self.trn_spcs['memory'],self.trn_spcs['val_spacing'],
                                                                self.trn_spcs['val_batches'])
        return ident

    def outputTensors(self,batch):
        batch = {k: v.to(self.device) for k, v in batch.items()}
        outputs = self(**batch)
        inputs = batch["input_ids"]
        labels = batch['labels']

        if LLMinfo().prediction_method[self.model_id] == 'mlm':
            idx = torch.where(inputs == self.tokenizer.mask_token_id)
            labels = labels[idx[0], idx[1]].detach()
            select = lambda t: None if t is None else t[idx[0], idx[1], :]
        else:
            idx = torch.where(labels[:,1:]!=-100)
            labels = labels[:,1:][idx[0], idx[1]].detach()
            select = lambda t: None if t is None else t[:,:-1][idx[0], idx[1], :]

        return SimpleNamespace(logits=select(outputs.logits),
                               labels=labels,)

    def trainstep(self,batch,epoch):
        """
        Single step through the model and metric computation
        """
        # Pass through model
        outputs = self.outputTensors(batch)

        # Get metrics
        nll_criterion = nn.CrossEntropyLoss().to(self.device)
        nll = nll_criterion(outputs.logits,outputs.labels)
        loss = nll

        # Log
        self.lgs['train']['nll'].append(nll.item())
        self.lgs['train']['acc'].append((torch.argmax(outputs.logits,dim=1) == outputs.labels).detach().float().mean().item())

        if epoch%self.trn_spcs['val_spacing'] == 0:
            self.lgs['train']['ece'].append(calibre4ECE(torch.vstack((torch.max(nn.Softmax(dim=1)(outputs.logits),dim=1)[0].detach(),
                                                                    (torch.argmax(outputs.logits,dim=1) == outputs.labels).detach().int())),
                                                        n_bins=11))
        else:
            self.lgs['train']['ece'].append(self.lgs['train']['ece'][-1])

        # Optimize
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        if self.scheduler is not None:
            self.scheduler.step()

    def validstep(self, val_iter, epoch):
        conf, corr = [], []
        nll_sum, n_tok = 0., 0
        nll_criterion = nn.CrossEntropyLoss(reduction='sum')
        with torch.no_grad():
            for _ in range(self.trn_spcs['val_batches']):
                out = self.outputTensors(next(val_iter))
                p = torch.softmax(out.logits, dim=1)
                conf.append(p.max(dim=1)[0])
                corr.append((p.argmax(dim=1) == out.labels).int())
                nll_sum += nll_criterion(out.logits, out.labels).item()
                n_tok += len(out.labels)
        conf = torch.cat(conf); corr = torch.cat(corr)
        nll = nll_sum/n_tok
        self.lgs['valid']['nll'].append(nll)
        self.lgs['valid']['acc'].append(corr.float().mean().item())
        self.lgs['valid']['ece'].append(calibre4ECE(torch.vstack((conf, corr)), n_bins=11))

    def earlystop(self,epoch,tolerance=1e-6,trainset=False):
        """
        1. Log current metrics if they are the best up to this point
        2. Assess whether the loop needs to stop
        """
        refset = 'train' if trainset else 'valid'
        # 1: Update best metrics when needed
        sg = self.metric_sign[self.trn_spcs['stop_function']] # 1 to minimize (loss,kld,ece), -1 to maximize (acc)
        # Update at first epoch, at first epoch after embedding reconstruction training and when it has stopped improving
        if (epoch == 0 or # initialization
            sg*self.lgs[refset][self.trn_spcs['stop_function']][-1] < sg*self.best[self.trn_spcs['stop_function']] - tolerance): # better than best point
            self.best['epoch'] = epoch
            # Copy metrics
            for mm in self.metrics: self.best[mm] = self.lgs[refset][mm][-1]
            # Copy parameters
            self.best['model'] =  {kk:vv.cpu().clone() for kk,vv in self.state_dict().items() if kk.startswith(self.trainLayers())}

        # 2: Stop loop when performance degrades
        continue_loop = True
        if epoch >= self.trn_spcs['memory'] and self.best['epoch'] < epoch-self.trn_spcs['memory']: continue_loop = False
        return continue_loop

    def trainloop(self,trn_loader,val_loader=None,epochs=-1,stop_metric='ece',memory=100,
                  deactivate_earlyStop=True,use_scheduler=True,val_spacing=20,val_batches=4):
        """
        Loop for training the model with early stopping
        """

        # Sanity checks
        if stop_metric not in self.metrics:
            raise Exception('Invalid stop_function identifier -> cannot log training optima')
        if val_spacing < val_batches:
            raise Exception('Should not run more batches for validation than for training, we are trying to save time raise: spacing spacing or lower valbatches')

        # Introduce training configuration
        self.trainConfig(epochs,stop_metric,memory,val_spacing,val_batches)
        self.val_steps = []

        # Loaders
        trn_iter = cycle(trn_loader)
        if val_loader is not None: val_iter = cycle(val_loader)
        # progress_bar = tqdm(range(epochs),'%s batches'%self.posthoc_lbl,position=2,leave=False)

        # Optimizer
        self._build_optimizer(epochs,use_scheduler)
        # Train loop
        continue_loop = True
        ee = -1
        while ee < epochs-1 and continue_loop:
            ee += 1
            if self.verbose: print('Epoch %d/%d - train'%(ee+1,epochs))
            # Trainset
            self.trainstep(next(trn_iter),ee)
            # Validset
            continue_loop = True
            if val_loader is not None:
                if ee%self.trn_spcs['val_spacing'] == 0 or ee == epochs-1:
                    if self.verbose: print('Epoch %d/%d - valid'%(ee+1,epochs))
                    self.validstep(val_iter,ee)
                    self.val_steps.append(ee)
                    continue_loop = self.earlystop(ee)
            else: continue_loop = self.earlystop(ee,trainset=True)
            continue_loop = True if deactivate_earlyStop else continue_loop
            # progress_bar.update(1 if continue_loop else progress_bar.total - progress_bar.n)
        self.load_state_dict(self.best['model'],strict=False)

    def _build_optimizer(self,n_steps,use_scheduler):
        for param in self.head.parameters(): param.requires_grad = True
        self.optimizer = optim.AdamW(self.head.parameters(),lr=self.learning_r); self.scheduler = None
        if use_scheduler:
            self.scheduler = get_cosine_schedule_with_warmup(self.optimizer,num_warmup_steps=int(0.1*n_steps),num_training_steps=n_steps)

    def _precisions(self):
        self.model.to(torch.float16)
        self.head.to(torch.float32)
        # Shared LLM -> the cast above undoes the calibrator's fp32 layers
        if self.calibrated is not None: self.calibrated._precisions()


    def test(self,tst_loader):
        """
        Evaluate a test batch
        """
        batch = next(cycle(tst_loader))
        # Pass into model
        with torch.no_grad():
            outputs = self.outputTensors(batch)
        # Get metrics
        nll_criterion = nn.CrossEntropyLoss().to(self.device)
        nll = float(nll_criterion(outputs.logits,outputs.labels).item())
        acc = np.round(100*float((torch.argmax(outputs.logits,dim=1) == outputs.labels).detach().int().cpu().numpy().mean()),3).item()
        ece = float(calibre23(torch.vstack((torch.max(nn.Softmax(dim=1)(outputs.logits),dim=1)[0].detach().cpu(),
                                                            (torch.argmax(outputs.logits,dim=1) == outputs.labels).detach().cpu().int())).numpy(),
                                                n_bins=11)[2])
        return {'nll':nll,'acc':acc,'ece':ece}

    def plotMetrics(self,metric=None,in_subplot=False,n_smooth=10,tittle='',pth='',ref_metric=None):
        # Sanity checks
        plot_val = len(self.lgs['valid']['nll'])>0
        dsets = ['train','valid'] if plot_val else ['train']

        # Plot a single metric or every single one
        plot_metrics = self.metrics if metric is None else [metric]
        if not in_subplot: # maybe we want just a plot for an external subplot
            plt.figure(figsize=(12,3))
        c_dict = {'train':'b','valid':'g','best':'m'}
        for ii,mm in enumerate(plot_metrics):
            # define ranges to plot
            plt.subplot(1,3,ii+1)
            # Reference line
            if ref_metric is not None:
                for rr in ref_metric.keys():
                    if mm in ref_metric[rr].keys():
                        plt.axhline(y=ref_metric[rr][mm], color=LLMinfo().tsc_color[rr], linestyle='--', linewidth=2)
            # Training curves
            for dset in dsets:
                yy = np.array(self.lgs[dset][mm])
                if dset == 'valid':
                    x_idx = np.array(self.val_steps)[:len(yy)]
                    yy = yy[:len(x_idx)]
                elif mm == 'ece':
                    x_idx = np.arange(0,len(yy),self.trn_spcs['val_spacing'])
                    yy = yy[x_idx]
                else:
                    x_idx = np.arange(len(yy))
                sparse = dset == 'valid' or mm == 'ece'
                aux_smooth = max(1, n_smooth//self.trn_spcs['val_spacing']) if sparse else n_smooth
                aux_smooth = int(min(aux_smooth, len(yy)))
                plt.plot(x_idx,yy,c=c_dict[dset],alpha=0.3)
                lg_smooth = aggregate(yy,aux_smooth)
                plt.plot(x_idx[::aux_smooth][:len(lg_smooth)],lg_smooth,c=c_dict[dset],alpha=0.9)
                if dset == 'valid' and self.best['epoch'] in x_idx:
                    plt.scatter(self.best['epoch'],self.best[mm],c=c_dict['best'])
            plt.xlim([0,len(self.lgs['train'][mm])-1]);plt.ylabel(mm)

        if not in_subplot:
            plt.suptitle(tittle + ['',' '][len(tittle)>0] + self.configID())
            plt.tight_layout()
            if len(pth):
                plt.savefig(pth + self.configID() + ' %s.png'%datetime.now().strftime("%y_%m_%d__%H_%M_%S"))

    def saveModel(self,pth=''):
        pth = pth.replace('.pth','')+ self.configID()
        torch.save({kk:vv for kk,vv in self.state_dict().items() if kk.startswith(self.trainLayers())}, pth + '.pth')
        savePKL({'best':self.best,'metrics':self.lgs,'specs':self.trn_spcs}, pth + '.pkl')

    def loadModel(self,pth=None,load_metrics=True):
        if pth is None: raise Exception('Please provide a model file path or enable self reference')
        self.load_state_dict(torch.load(pth.replace('.pth','') + '.pth'),strict=False)
        if load_metrics:
            aux = loadPKL(pth.replace('.pth','') + '.pkl')
            self.best = aux['best']
            self.lgs = aux['metrics']
            self.trn_spcs = aux['specs']

    def calibParams(self):
        """
        Learnt parameters in the format tokenMaskPrediction expects (tmprtr for TSC/PLT/VCT, ats state_dict for ATS)
        LAD has no tokenMaskPrediction equivalent -> evaluate passing the postHOC object itself as model with tmprtr=None
        """
        with torch.no_grad():
            if self.posthoc_lbl == 'TSC':
                return self.head.log_temperature.exp()[0].cpu().numpy()
            elif self.posthoc_lbl == 'PLT':
                return torch.cat((self.head.W,self.head.B)).cpu().numpy()
            elif self.posthoc_lbl == 'VCT':
                return torch.vstack((self.head.W,self.head.B)).cpu().numpy()
            elif self.posthoc_lbl in ['ATS','LAD']:
                return {kk:vv.cpu().clone() for kk,vv in self.head.mlp.state_dict().items()}

    def trainLayers(self):
        return ('head.',)
