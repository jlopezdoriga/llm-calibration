import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup
import matplotlib.pyplot as plt
import warnings
from datetime import datetime
from itertools import cycle
from tqdm.auto import tqdm
from models_classes.llmMeta import LLMinfo
from models_classes.lexTokens import lexicalCategories
from models_classes.paths import Paths
from functions.calibrationFunctions import calibre23,calibre4ECE
from functions.miscellaneousFunctions import aggregate
from functions.plotFunctions import temperatureEv

# Filter out the specific L-BFGS tensor-to-scalar warning
warnings.filterwarnings("ignore", category=UserWarning, message="Converting a tensor with requires_grad=True")

class ModelWithTemperature(nn.Module):
    """
    A thin decorator, which wraps a model with temperature scaling
    model (nn.Module):
        A classification neural network
        NB: Output of the neural network should be the classification logits,
            NOT the softmax (or log softmax)!
    """
    def __init__(self, model,md_label,tokenizer,device=None,tokenizer_lex_list=None,learningrate=1e-2,trn_fnc='nll',
                 ref_fnc='ece',t_init=1.,smooth_n=10,tlex=False,activate_tlex=0):
        super(ModelWithTemperature, self).__init__()
        self.model = model
        self.device = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.tokenizer=tokenizer
        self.model_id = md_label
        self.mlm = LLMinfo().prediction_method[md_label] == 'mlm'
        self.tlex = tlex
        self.activate_tlex = np.max([activate_tlex,0]) # epoch to allow T to split and differentiate
        self.tokenizer_lex = tokenizer_lex_list if tokenizer_lex_list is None else torch.tensor(tokenizer_lex_list)
        self.temp_init = torch.tensor(t_init).to(device)
        self.temp_reference = self.temp_init.clone()
        temperature = torch.ones(1,device=device,requires_grad=True) * self.temp_init
        
        self.log_temperature = nn.Parameter(torch.log(temperature))
        self.metrics = ['nll','acc','ece','kece']
        self.dsets = ['train','valid']
        self.lgs = {mm:{kk:[] for kk in self.dsets} for mm in self.metrics}

        self.temperature_history = []
        if self.tlex:
            self.temperature_history.append(self.temp_init*torch.ones(len(lexicalCategories().lexAll),device=self.device))
        else:
            self.temperature_history.append(self.temp_init)
        self.best_temperature = self.temperature_history[0].detach().clone().cpu()
        self.best_val_metric = None
        self.best_metrics = {mm:None for mm in self.metrics}
        self.ref_fnc = ref_fnc
        self.trn_fnc = trn_fnc
        hyperboreas = {'bert':.01,
                       'distbert':.01,
                       'distilgpt2':.01,
                       'gpt2':.01,
                       'roberta':.01,
                       'qwen7b': .01,
                       'mistral':.01,
                       'llama3': .01,
                       }
        if self.tlex:
            self.learning_r = hyperboreas[md_label] if learningrate is None else learningrate
        else:
            self.learning_r = learningrate # default 0.01 -> 1e-4

        self.smooth_n = smooth_n # Number of batches to aggregate for training curve

    def forward(self, **kwargs):
        outputs = self.model(**kwargs)
        return outputs.logits if hasattr(outputs, 'logits') else outputs

    # This function probably should live outside of this class, but whatever
    def set_temperature(self, train_loader,valid_loader,run_batches=0,plot_training=False):
        """
        Tune the tempearature of the model (using the validation set).
        We're going to set it to optimize NLL.
        valid_loader (DataLoader): validation set loader
        """
        nll_criterion = nn.CrossEntropyLoss().to(self.device)

        self.eval()
        for param in self.parameters():
            param.requires_grad = False
        self.log_temperature.requires_grad = True

        run_batches = run_batches if (run_batches>0  and run_batches<=len(valid_loader)) else len(valid_loader)
        # Next: optimize the temperature w.r.t. NLL
        # optimizer = optim.Adam([self.log_temperature], lr=self.learning_r)
        optimizer = optim.AdamW([self.log_temperature], lr=self.learning_r)
        sch_batches = self.activate_tlex if self.tlex else run_batches
        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=int(0.05 * sch_batches),
                                                    num_training_steps= sch_batches,
                                                    num_cycles=0.5,
                                                    last_epoch=-1,)

        # Compute inputs
        progress_bar = tqdm(range(run_batches),'%s Batches'%['Tglob','Tlex'][self.tlex],position=3,leave=False)

        train_iter = cycle(train_loader)
        valid_iter = cycle(valid_loader)
        for epoch in range(run_batches):
            if self.tlex and epoch == self.activate_tlex:
                self.temp_reference = self.log_temperature.exp().detach().clone()
                del optimizer, scheduler
                log_temperature = torch.ones(len(lexicalCategories().lexAll),device=self.device,requires_grad=True) * self.log_temperature.item()
                self.log_temperature = nn.Parameter(log_temperature) # log already coming from Tglob
                # optimizer = optim.Adam([self.log_temperature], lr=self.learning_r*0.1)
                optimizer = optim.AdamW([self.log_temperature], lr=self.learning_r*0.1)
                rem_batches = run_batches - self.activate_tlex
                scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                            num_warmup_steps=int(0.05*rem_batches),
                                                            num_training_steps=rem_batches,
                                                            num_cycles=0.5,
                                                            last_epoch=-1,)

            ######################################################################################################
            # VALIDATION
            ######################################################################################################
            with torch.no_grad():
                batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(valid_iter).items()}
                if self.mlm:
                    idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                    labels = batch['labels'][idx[0], idx[1]].detach()
                    logits = self(**batch)[idx[0],idx[1], :].detach()
                else:
                    idx = torch.where(batch["labels"][:,1:]!=-100)
                    labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                    logits = self(**batch)[:,:-1][idx[0],idx[1], :].detach()
                if self.tlex and epoch >= self.activate_tlex:
                    invT = 1.0 / torch.exp(self.log_temperature[self.tokenizer_lex.long()])
                else:
                    invT = 1. / torch.exp(self.log_temperature)
                logits_sc = logits * invT

                probs = nn.Softmax(dim=-1)(logits_sc)
                if torch.any(torch.isnan(probs)):
                    print('Valid',self.log_temperature)
                conf = probs[np.arange(labels.shape[0]),labels]
                acc_val = (torch.argmax(logits_sc,dim=1) == labels).detach().float().mean().item()
                # match =(torch.argmax(probs,dim=1).detach() == labels).int().float()
                # ece_val = calibre23((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                #                                   (torch.argmax(logits_sc,dim=1) == labels).detach().int())).numpy()),
                #                                   n_bins=11)[2]
                ece_val = calibre4ECE(torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                                   (torch.argmax(logits_sc,dim=1) == labels).detach().int())),
                                      n_bins=11)
                nll_val = nll_criterion(logits_sc, labels)
                # print('Epoch %d'%epoch,'validation',self.log_temperature)
                kece_val = kern_ece(probs,labels,device=self.device)
                
                del batch, logits, logits_sc, labels

            ######################################################################################################
            # TRAIN
            ######################################################################################################
            with torch.no_grad():
                batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(train_iter).items()}
                if self.mlm:
                    idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                    labels = batch['labels'][idx[0], idx[1]].detach()
                    logits = self(**batch)[idx[0],idx[1], :].detach()
                else:
                    idx = torch.where(batch["labels"][:,1:]!=-100)
                    labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                    logits = self(**batch)[:,:-1][idx[0],idx[1], :].detach()
            optimizer.zero_grad()
            if self.tlex and epoch >= self.activate_tlex:
                invT = 1.0 / torch.exp(self.log_temperature[self.tokenizer_lex.long()])
            else:
                invT = 1. / torch.exp(self.log_temperature)
            logits_sc = logits * invT
            
            probs = nn.Softmax(dim=-1)(logits_sc)
            if torch.any(torch.isnan(probs)):
                print('Trained',self.log_temperature)
            nll = nll_criterion(logits_sc, labels)
            kece = kern_ece(probs,labels,device=self.device)
            with torch.no_grad():
                conf = probs[np.arange(labels.shape[0]),labels]
                acc = (torch.argmax(logits_sc,dim=1) == labels).detach().float().mean().item()
                ece = calibre4ECE((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                                (torch.argmax(logits_sc,dim=1) == labels).detach().int()))),
                                                 n_bins=11)

            ######################################################################################################
            # OPTIMIZATION
            ######################################################################################################
            if self.tlex and epoch >= self.activate_tlex:
                loss = nll if self.trn_fnc == 'nll' else kece
            else:
                loss = nll if self.trn_fnc == 'nll' else kece
            
            loss.backward()
            optimizer.step()
            scheduler.step()

            ######################################################################################################
            # LOGS
            ######################################################################################################
            aux_lgs = [[nll.item(),nll_val.item()],[acc,acc_val],[ece,ece_val],[kece.item(),kece_val.item()]]
            for i1,mm in enumerate(self.metrics): 
                for i2,dd in enumerate(self.dsets):
                    self.lgs[mm][dd].append(aux_lgs[i1][i2])
            if self.tlex and epoch < self.activate_tlex:
                self.temperature_history.append(self.log_temperature.exp().detach().clone()*torch.ones(len(lexicalCategories().lexAll),device=self.device))
            else:
                self.temperature_history.append(self.log_temperature.exp().detach().clone())

            # Keep track of the results
            if self.ref_fnc == 'ece':
                metric = self.lgs['ece']['valid']
            elif self.ref_fnc == 'acc':
                metric = self.lgs['acc']['valid']
            else:
                metric = self.lgs['nll']['valid']

            if (len(metric) == 1 or metric[-1] < self.best_val_metric) or (self.ref_fnc is None):
                self.best_temperature = self.log_temperature.exp().detach().clone()
                if self.tlex and epoch < self.activate_tlex:
                    self.best_temperature = self.log_temperature.exp().detach().clone()*torch.ones(len(lexicalCategories().lexAll),device=self.device)
                else:
                    self.best_temperature = self.log_temperature.exp().detach().clone()
                self.best_val_metric = metric[-1]
                self.best_metrics = {mm:self.lgs[mm]['valid'] for mm in self.best_metrics.keys()}
            del batch, logits, logits_sc, labels
            progress_bar.update(1)
        
        # Fix format of Temperature log
        if self.tlex:
            self.temperature_history = torch.vstack(self.temperature_history).cpu()
        else:
            self.temperature_history = torch.tensor(self.temperature_history).cpu()

    def plotTraining(self,ds_label,smooth_n=None,none_metrics=[],tittle='',savepath=''):
        smooth_n = self.smooth_n if smooth_n is None else smooth_n
        cols = len(self.metrics)
        plt.figure(figsize=(13,5))
        for jj in range(cols):
            plt.subplot(2,cols,jj+1)
            for ii,dset in enumerate(['train','valid']):
                plt.plot(self.lgs[self.metrics[jj]][dset],c=['blue','limegreen'][ii],alpha=0.3)
                lg_smooth = aggregate(self.lgs[self.metrics[jj]][dset],smooth_n)
                plt.plot(np.arange(len(lg_smooth))*smooth_n,lg_smooth,c=['blue','limegreen'][ii])
                plt.xlim([0,len(self.lgs[self.metrics[jj]][dset])-1]); plt.ylabel(['NLL','Accuracy','ECE','KECE'][jj])
            if self.tlex and self.activate_tlex>0:
                plt.axvline(x=self.activate_tlex, color='magenta', linestyle='-.', linewidth=2)
                # Smoothed result closest to the breaking point using the last set -> validation
                idx = self.activate_tlex -1
                plt.axhline(y=np.mean(self.lgs[self.metrics[jj]]['valid'][:idx]), color='magenta', linestyle='--', linewidth=2)
            if len(none_metrics)>jj:
                plt.axhline(y=none_metrics[jj], color='indigo', linestyle='--', linewidth=2)
        plt.subplot(2,1,2)
        temperatureEv(temperatures=self.temperature_history,in_subplot=True,tlex=self.tlex,t_break=self.activate_tlex)
        identifier = 'md_%s ds_%s refFnc_%s trnFnc_%s lr_%d t_%s'%(self.model_id,ds_label,self.ref_fnc,self.trn_fnc,
                                                                   np.log10(1/self.learning_r),['glob','lex'][self.tlex])
        aux_tittle = 'T training loss %s (T_f=%.4f,T_g=%.4f)'%(identifier,self.best_temperature.cpu().numpy().mean(),
                                                               self.temp_reference)
        tittle = aux_tittle + ['',' '][len(tittle)>0] + tittle; plt.suptitle(tittle); plt.tight_layout()
        if len(savepath):
            savepath += 't_training %s %d_epochs.png'%(identifier,len(self.lgs['ece']['train']))
            plt.savefig(savepath)

class ModelWithPlatt(nn.Module):
    """
    A thin decorator, which wraps a model with Platt scaling
    model (nn.Module):
        A classification neural network
        NB: Output of the neural network should be the classification logits,
            NOT the softmax (or log softmax)!
    """
    def __init__(self, model,md_label,tokenizer,device=None,learningrate=1e-4,trn_fnc='nll',ref_fnc='ece'):
        super(ModelWithPlatt, self).__init__()
        self.model = model
        self.tokenizer=tokenizer
        self.model_id = md_label
        self.mlm = LLMinfo().prediction_method[md_label] == 'mlm'
        if device is None:
            self.device = self.model.device
        else:
            self.device = device
        vocab_dim = len(np.load(Paths().vocab + '%s.npy'%LLMinfo().model_checkpoints[md_label].replace('/','_')))
        w = torch.tensor([1.],device=device,requires_grad=True)
        self.plattW = nn.Parameter(w)
        b = torch.tensor([0.],device=device,requires_grad=True)
        self.plattB = nn.Parameter(b)
    
        self.metrics = ['nll','acc','ece']
        self.dsets = ['train','valid']
        self.lgs = {mm:{kk:[] for kk in self.dsets} for mm in self.metrics}
        self.best_platt = torch.tensor([self.plattW.detach().clone().cpu(),self.plattB.detach().clone().cpu()])
        self.best_val_metric = None
        self.best_metrics = {mm:None for mm in self.metrics}
        self.ref_fnc = ref_fnc
        self.trn_fnc = trn_fnc
        self.learning_r = learningrate

    def forward(self, **kwargs):
        outputs = self.model(**kwargs)
        return outputs.logits if hasattr(outputs, 'logits') else outputs      

    # This function probably should live outside of this class, but whatever
    def set_platt(self, train_loader,valid_loader,run_batches=0,plot_training=False):
        """
        Tune the temperature of the model (using the validation set).
        We're going to set it to optimize NLL.
        valid_loader (DataLoader): validation set loader
        """
        nll_criterion = nn.CrossEntropyLoss().to(self.device)

        self.eval()
        for param in self.parameters():
            param.requires_grad = False
        self.plattW.requires_grad = True
        self.plattB.requires_grad = True

        # Next: optimize the temperature w.r.t. NLL
        optimizer = optim.AdamW([self.plattB,self.plattW], lr=self.learning_r)
        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=int(0.1 * run_batches),
                                                    num_training_steps= run_batches,
                                                    num_cycles=0.5,
                                                    last_epoch=-1,)

        # Compute inputs
        progress_bar = tqdm(range(run_batches),'Platt Batches',position=3,leave=False)

        train_iter = cycle(train_loader)
        valid_iter = cycle(valid_loader)
        for epoch in range(run_batches):
            ######################################################################################################
            # VALIDATION
            ######################################################################################################
            with torch.no_grad():
                batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(valid_iter).items()}
                if self.mlm:
                    idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                    labels = batch['labels'][idx[0], idx[1]].detach()
                    logits = self(**batch)[idx[0],idx[1], :].detach()
                else:
                    idx = torch.where(batch["labels"][:,1:]!=-100)
                    labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                    logits = self(**batch)[:,:-1][idx[0],idx[1], :].detach()
                logits_sc = logits * self.plattW + self.plattB
                probs = nn.Softmax(dim=-1)(logits_sc)
                conf = probs[np.arange(labels.shape[0]),labels]
                acc_val = (torch.argmax(logits_sc,dim=1) == labels).detach().cpu().float().mean().item()
                ece_val = calibre4ECE((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                        (torch.argmax(logits_sc,dim=1) == labels).detach().int()))),
                                        n_bins=11)
                # ece_val = calibre23((torch.vstack((torch.max(probs,dim=1)[0].detach().cpu(),
                #                                   (torch.argmax(logits_sc,dim=1) == labels).detach().cpu().int())).numpy()),
                #                                   n_bins=11)[2]
                nll_val = nll_criterion(logits_sc, labels)
                
                del batch, logits, logits_sc, labels

            ######################################################################################################
            # TRAIN
            ######################################################################################################
            with torch.no_grad():
                batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(train_iter).items()}
                if self.mlm:
                    idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                    labels = batch['labels'][idx[0], idx[1]].detach()
                    logits = self(**batch)[idx[0],idx[1], :].detach()
                else:
                    idx = torch.where(batch["labels"][:,1:]!=-100)
                    labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                    logits = self(**batch)[:,:-1][idx[0],idx[1], :].detach()
            optimizer.zero_grad()
            logits_sc = logits * self.plattW + self.plattB
            probs = nn.Softmax(dim=-1)(logits_sc)
            nll = nll_criterion(logits_sc, labels)
            with torch.no_grad():
                conf = probs[np.arange(labels.shape[0]),labels]
                acc = (torch.argmax(logits_sc,dim=1) == labels).detach().cpu().float().mean().item()
                # ece = calibre23(torch.vstack((torch.max(probs,dim=1)[0].detach().cpu(),
                #                               (torch.argmax(logits_sc,dim=1) == labels).detach().cpu().int())).numpy(),
                #                 n_bins=11)[2]
                ece = calibre4ECE((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                  (torch.argmax(logits_sc,dim=1) == labels).detach().int()))),
                                  n_bins=11)
            ######################################################################################################
            # OPTIMIZATION
            ######################################################################################################
            loss = nll
            loss.backward()
            optimizer.step()
            scheduler.step()
            ######################################################################################################
            # LOGS
            ######################################################################################################
            aux_lgs = [[nll.item(),nll_val.item()],[acc,acc_val],[ece,ece_val],]
            for i1,mm in enumerate(self.metrics): 
                for i2,dd in enumerate(self.dsets):
                    self.lgs[mm][dd].append(aux_lgs[i1][i2])

            # Keep track of the results
            if self.ref_fnc == 'ece':
                metric = self.lgs['ece']['valid']
            elif self.ref_fnc == 'acc':
                metric = self.lgs['acc']['valid']
            else:
                metric = self.lgs['nll']['valid']

            if (len(metric) == 1 or metric[-1] < self.best_val_metric) or (self.ref_fnc is None):
                self.best_platt = torch.tensor([self.plattW.detach().clone().cpu(),self.plattB.detach().clone().cpu()])
                self.best_val_metric = metric[-1]
                self.best_metrics = {mm:self.lgs[mm]['valid'] for mm in self.best_metrics.keys()}
            del batch, logits, logits_sc, labels
            progress_bar.update(1)

class ModelWithVectorScaling(nn.Module):
    """
    A thin decorator, which wraps a model with Platt scaling
    model (nn.Module):
        A classification neural network
        NB: Output of the neural network should be the classification logits,
            NOT the softmax (or log softmax)!
    """
    def __init__(self, model,md_label,tokenizer,device=None,learningrate=1e-4,trn_fnc='nll',ref_fnc='ece'):
        super(ModelWithVectorScaling, self).__init__()
        self.model = model
        self.tokenizer=tokenizer
        self.model_id = md_label
        self.mlm = LLMinfo().prediction_method[md_label] == 'mlm'
        if device is None:
            self.device = self.model.device
        else:
            self.device = device
        vocab_dim = len(np.load(Paths().vocab + '%s.npy'%LLMinfo().model_checkpoints[md_label].replace('/','_')))
        w = torch.ones(vocab_dim,device=device,requires_grad=True)
        self.plattW = nn.Parameter(w)
        b = torch.zeros(vocab_dim,device=device,requires_grad=True)
        self.plattB = nn.Parameter(b)
    
        self.metrics = ['nll','acc','ece']
        self.dsets = ['train','valid']
        self.lgs = {mm:{kk:[] for kk in self.dsets} for mm in self.metrics}
        self.best_vector = torch.vstack((self.plattW.detach().clone().cpu(),self.plattB.detach().clone().cpu()))
        self.best_val_metric = None
        self.best_metrics = {mm:None for mm in self.metrics}
        self.ref_fnc = ref_fnc
        self.trn_fnc = trn_fnc
        self.learning_r = learningrate

    def forward(self, **kwargs):
        outputs = self.model(**kwargs)
        return outputs.logits if hasattr(outputs, 'logits') else outputs      

    # This function probably should live outside of this class, but whatever
    def set_vector(self, train_loader,valid_loader,run_batches=0,plot_training=False):
        """
        Tune the temperature of the model (using the validation set).
        We're going to set it to optimize NLL.
        valid_loader (DataLoader): validation set loader
        """
        nll_criterion = nn.CrossEntropyLoss().to(self.device)

        self.eval()
        for param in self.parameters():
            param.requires_grad = False
        self.plattW.requires_grad = True
        self.plattB.requires_grad = True

        # Next: optimize the temperature w.r.t. NLL
        optimizer = optim.AdamW([self.plattB,self.plattW], lr=self.learning_r)
        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=int(0.1 * run_batches),
                                                    num_training_steps= run_batches,
                                                    num_cycles=0.5,
                                                    last_epoch=-1,)

        # Compute inputs
        progress_bar = tqdm(range(run_batches),'Platt Batches',position=3,leave=False)

        train_iter = cycle(train_loader)
        valid_iter = cycle(valid_loader)
        for epoch in range(run_batches):
            ######################################################################################################
            # VALIDATION
            ######################################################################################################
            with torch.no_grad():
                batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(valid_iter).items()}
                if self.mlm:
                    idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                    labels = batch['labels'][idx[0], idx[1]].detach()
                    logits = self(**batch)[idx[0],idx[1], :].detach()
                else:
                    idx = torch.where(batch["labels"][:,1:]!=-100)
                    labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                    logits = self(**batch)[:,:-1][idx[0],idx[1], :].detach()
                logits_sc = logits * self.plattW + self.plattB
                probs = nn.Softmax(dim=-1)(logits_sc)
                conf = probs[np.arange(labels.shape[0]),labels]
                acc_val = (torch.argmax(logits_sc,dim=1) == labels).detach().cpu().float().mean().item()
                ece_val = calibre4ECE((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                        (torch.argmax(logits_sc,dim=1) == labels).detach().int()))),
                                        n_bins=11)
                nll_val = nll_criterion(logits_sc, labels)
                
                del batch, logits, logits_sc, labels

            ######################################################################################################
            # TRAIN
            ######################################################################################################
            with torch.no_grad():
                batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(train_iter).items()}
                if self.mlm:
                    idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                    labels = batch['labels'][idx[0], idx[1]].detach()
                    logits = self(**batch)[idx[0],idx[1], :].detach()
                else:
                    idx = torch.where(batch["labels"][:,1:]!=-100)
                    labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                    logits = self(**batch)[:,:-1][idx[0],idx[1], :].detach()
            optimizer.zero_grad()
            logits_sc = logits * self.plattW + self.plattB
            probs = nn.Softmax(dim=-1)(logits_sc)
            nll = nll_criterion(logits_sc, labels)
            with torch.no_grad():
                conf = probs[np.arange(labels.shape[0]),labels]
                acc = (torch.argmax(logits_sc,dim=1) == labels).detach().cpu().float().mean().item()
                ece = calibre4ECE((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                        (torch.argmax(logits_sc,dim=1) == labels).detach().int()))),
                                        n_bins=11)
            ######################################################################################################
            # OPTIMIZATION
            ######################################################################################################
            loss = nll
            loss.backward()
            optimizer.step()
            scheduler.step()
            ######################################################################################################
            # LOGS
            ######################################################################################################
            aux_lgs = [[nll.item(),nll_val.item()],[acc,acc_val],[ece,ece_val],]
            for i1,mm in enumerate(self.metrics): 
                for i2,dd in enumerate(self.dsets):
                    self.lgs[mm][dd].append(aux_lgs[i1][i2])

            # Keep track of the results
            if self.ref_fnc == 'ece':
                metric = self.lgs['ece']['valid']
            elif self.ref_fnc == 'acc':
                metric = self.lgs['acc']['valid']
            else:
                metric = self.lgs['nll']['valid']

            if (len(metric) == 1 or metric[-1] < self.best_val_metric) or (self.ref_fnc is None):
                self.best_vector = torch.vstack((self.plattW.detach().clone().cpu(),self.plattB.detach().clone().cpu()))
                self.best_val_metric = metric[-1]
                self.best_metrics = {mm:self.lgs[mm]['valid'] for mm in self.best_metrics.keys()}
            del batch, logits, logits_sc, labels
            progress_bar.update(1)

class ModelWithATS(nn.Module):
    """
    A thin decorator, which wraps a model with Platt scaling
    model (nn.Module):
        A classification neural network
        NB: Output of the neural network should be the classification logits,
            NOT the softmax (or log softmax)!
    """
    def __init__(self, model,md_label,tokenizer,device=None,learningrate=1e-4,trn_fnc='nll',ref_fnc='ece'):
        super(ModelWithATS, self).__init__()
        self.model = model
        self.tokenizer=tokenizer
        self.model_id = md_label
        self.mlm = LLMinfo().prediction_method[md_label] == 'mlm'
        if device is None:
            self.device = self.model.device
        else:
            self.device = device
        self.hidden_dim = model.config.hidden_size
        self.ats_mlp = nn.Sequential(nn.Linear(self.hidden_dim,self.hidden_dim),nn.ReLU(),nn.Linear(self.hidden_dim,1)).to(device).to(model.dtype)
        # self.ats_mlp = nn.Sequential(nn.Linear(self.hidden_dim,128),nn.ReLU(),nn.Linear(128,1)).to(device).to(model.dtype)
        self.metrics = ['nll','acc','ece']
        self.dsets = ['train','valid']
        self.lgs = {mm:{kk:[] for kk in self.dsets} for mm in self.metrics}
        self.best_ats = self.ats_mlp.state_dict()
        self.best_val_metric = None
        self.best_metrics = {mm:None for mm in self.metrics}
        self.ref_fnc = ref_fnc
        self.trn_fnc = trn_fnc
        self.learning_r = learningrate

    def forward(self, **kwargs):
        with torch.no_grad():
            outputs = self.model(**kwargs,output_hidden_states=True)
            last_state = outputs.hidden_states[-1]
        temperature = self.ats_mlp(last_state).exp()
        outputs.logits = outputs.logits/temperature
        return outputs      
        # return outputs.logits if hasattr(outputs, 'logits') else outputs      

    # This function probably should live outside of this class, but whatever
    def set_ats(self, train_loader,valid_loader,run_batches=0,plot_training=False):
        """
        Tune the temperature of the model (using the validation set).
        We're going to set it to optimize NLL.
        valid_loader (DataLoader): validation set loader
        """
        nll_criterion = nn.CrossEntropyLoss().to(self.device)

        self.eval()
        for param in self.parameters():
            param.requires_grad = False
        for param in self.ats_mlp.parameters():
            param.requires_grad = True

        # Next: optimize the temperature w.r.t. NLL
        optimizer = optim.AdamW(self.ats_mlp.parameters(), lr=self.learning_r)
        scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=int(0.1 * run_batches),
                                                    num_training_steps= run_batches,
                                                    num_cycles=0.5,
                                                    last_epoch=-1,)

        # Compute inputs
        progress_bar = tqdm(range(run_batches),'ATS Batches',position=3,leave=False)

        train_iter = cycle(train_loader)
        valid_iter = cycle(valid_loader)
        for epoch in range(run_batches):
            ######################################################################################################
            # VALIDATION
            ######################################################################################################
            batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(valid_iter).items()}
            if self.mlm:
                idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                labels = batch['labels'][idx[0], idx[1]].detach()
                logits = self(**batch).logits[idx[0],idx[1], :]
            else:
                idx = torch.where(batch["labels"][:,1:]!=-100)
                labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                logits = self(**batch).logits[:,:-1][idx[0],idx[1], :]
            probs = nn.Softmax(dim=-1)(logits)
            conf = probs[np.arange(labels.shape[0]),labels]
            acc_val = (torch.argmax(logits,dim=1) == labels).detach().cpu().float().mean().item()
            ece_val = calibre4ECE((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                  (torch.argmax(logits,dim=1) == labels).detach().int()))),
                                  n_bins=11)
            nll_val = nll_criterion(logits, labels)
                
            del batch, logits, labels

            ######################################################################################################
            # TRAIN
            ######################################################################################################
            batch = {k: (torch.stack(v).to(self.device) if isinstance(v, list) else v.to(self.device)) for k, v in next(train_iter).items()}
            optimizer.zero_grad()
            if self.mlm:
                idx = torch.where(batch["input_ids"] == self.tokenizer.mask_token_id)
                labels = batch['labels'][idx[0], idx[1]].detach()
                logits = self(**batch).logits[idx[0],idx[1], :]
            else:
                idx = torch.where(batch["labels"][:,1:]!=-100)
                labels = batch['labels'][:,1:][idx[0], idx[1]].detach()
                logits = self(**batch).logits[:,:-1][idx[0],idx[1], :]
            probs = nn.Softmax(dim=-1)(logits)
            nll = nll_criterion(logits, labels)
            with torch.no_grad():
                conf = probs[np.arange(labels.shape[0]),labels]
                acc = (torch.argmax(logits,dim=1) == labels).detach().cpu().float().mean().item()
                ece = calibre4ECE((torch.vstack((torch.max(probs,dim=1)[0].detach(),
                                        (torch.argmax(logits,dim=1) == labels).detach().int()))),
                                        n_bins=11)
            ######################################################################################################
            # OPTIMIZATION
            ######################################################################################################
            loss = nll
            loss.backward()
            optimizer.step()
            scheduler.step()
            ######################################################################################################
            # LOGS
            ######################################################################################################
            aux_lgs = [[nll.item(),nll_val.item()],[acc,acc_val],[ece,ece_val],]
            for i1,mm in enumerate(self.metrics): 
                for i2,dd in enumerate(self.dsets):
                    self.lgs[mm][dd].append(aux_lgs[i1][i2])

            # Keep track of the results
            if self.ref_fnc == 'ece':
                metric = self.lgs['ece']['valid']
            elif self.ref_fnc == 'acc':
                metric = self.lgs['acc']['valid']
            else:
                metric = self.lgs['nll']['valid']

            if (len(metric) == 1 or metric[-1] < self.best_val_metric) or (self.ref_fnc is None):
                self.best_ats = self.ats_mlp.state_dict()
                self.best_val_metric = metric[-1]
                self.best_metrics = {mm:self.lgs[mm]['valid'] for mm in self.best_metrics.keys()}
            del batch, logits, labels
            progress_bar.update(1)