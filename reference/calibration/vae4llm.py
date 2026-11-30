# NEW CODE
import numpy as np
import math
import torch
from torch import nn,optim
# from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup
import matplotlib.pyplot as plt
from itertools import cycle
from types import SimpleNamespace
from datetime import datetime
import copy
from functions.llmFunctions import untangle

from functions.miscellaneousFunctions import check_dir, plint, savePKL, loadPKL, addEntry, aggregate
from functions.calibrationFunctions import calibre23,calibre4ECE
from models_classes.llmMeta import LLMinfo
from models_classes.paths import Paths

class VALM(nn.Module):
    """
    VAE placed in a LLM to reconstruct and add noise to the embedding before generating the logits probabilities
    """
    def __init__(self,model_id,model_llm,ds_label,latent_dim=8,mc=5,device=None,learningrate=1e-6,verbose=False,
                 beta=1.,tokenizer=None,sampleC=False,v_depth=1):
        super(VALM,self).__init__()
        # Overall config
        self.model_id = model_id
        self.model = untangle(model_llm,model_id)
        self.model.config.use_cache = False
        self.tokenizer = tokenizer
        self.ddbb_id = ds_label
        self.device = device if device is not None else model_llm.device
        self.verbose = verbose
        # Architecture config
        self.v_depth = v_depth
        self.lat_dim = latent_dim
        self.emb_dim = model_llm.get_input_embeddings().embedding_dim
        self.voc_dim = model_llm.config.vocab_size
        self.sampleC = sampleC # whether sampling is performed at the VAE latent space (Z False) or afterwards at embedding space (C True)
        self.log_temperature = nn.Parameter(torch.zeros(1, device=self.device), requires_grad=False)
        # Training config
        self.mc_samples = mc
        self.learning_r = learningrate
        self.beta = beta

        # Freeze LLM (already frozen but ensure)
        for _,layer in self.model.named_children():
            for param in layer.parameters():
                param.requires_grad = False
        
        # Build stochastic module
        self._stochastic_module()

        # Fix floating point precision
        self._precisions()

        # Logs
        self.metrics = ['mse','acc','ece','nll','kld','elb','tmp']
        self.metric_sign = {mm:1. if mm!='acc' else -1. for mm in self.metrics} # indicate with -1 the ones that need to be maximized
        self.lgs = {'train':{mm:[] for mm in self.metrics},
                    'valid':{mm:[] for mm in self.metrics},}
        self.best = {mm:-1 for mm in ['epoch'] + self.metrics}
        self.best['model'] =  {kk:vv.cpu().clone() for kk,vv in self.state_dict().items() if kk.startswith(self.trainLayers())}
        self.trn_spcs = {'epochs_rec':-1,'epochs_cal':-1,'stop_function':'','trn_function':'','memory':-1,'train_temp':False,'val_spacing':1}

    def _stochastic_module(self):
        """
        Builds stochastic module in separate function for cleaner __init__
        """

        # self.act = nn.ReLU()
        self.act = nn.LeakyReLU()
        # self.drop = nn.Dropout(p=0.5)

        if self.v_depth == 1:
            self.layer_szs = [self.emb_dim,self.lat_dim]
        elif self.v_depth == 2:
            self.layer_szs = [self.emb_dim,self.emb_dim,self.lat_dim]
        elif self.v_depth == 3:
            self.lat_dim *= 2
            self.layer_szs = [self.emb_dim,self.lat_dim]
        elif self.v_depth == 4:
            self.lat_dim *= 2
            self.layer_szs = [self.emb_dim,2*self.emb_dim,self.lat_dim]
        else:
            raise Exception('Specify layer sizes in class')
        
        enc = []; dec=[]
        for ii in range(len(self.layer_szs)-1):
            not_last = ii < len(self.layer_szs)-2
            dec_out_sz = self.emb_dim*2 if self.sampleC else self.emb_dim
            ienc = [
                    nn.Linear(self.layer_szs[ii],self.layer_szs[ii+1] if not_last else 2*self.layer_szs[ii+1]),
                    nn.LayerNorm(self.layer_szs[ii+1]) if not_last else None,
                    self.act if not_last else None,
                    ]
            idec = [
                    nn.Linear(self.layer_szs[-ii-1],self.layer_szs[-ii-2] if not_last else dec_out_sz),
                    nn.LayerNorm(self.layer_szs[-ii-2]) if not_last else None,
                    self.act if not_last else None,
                    ]
            enc += [nn.Sequential(*[ee for ee in ienc if ee is not None])]
            dec += [nn.Sequential(*[dd for dd in idec if dd is not None])]
        self.enc = nn.Sequential(*enc).to(self.device)
        self.dec = nn.Sequential(*dec).to(self.device)


        std = LLMinfo().initializationScale[self.model_id]
        for mod in (self.enc, self.dec):
            linears = [ll for ll in mod.modules() if isinstance(ll,nn.Linear)]
            for ll in linears:
                torch.nn.init.normal_(ll.weight, mean=0., std=std)
            torch.nn.init.zeros_(linears[-1].weight)
            torch.nn.init.zeros_(linears[-1].bias)
            if mod is self.dec and self.sampleC:
                torch.nn.init.constant_(linears[-1].bias[self.emb_dim:], -10.)

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        batch = {'input_ids': input_ids,'attention_mask': attention_mask.to(torch.float16),'labels': labels}
        bsz,bln = batch['labels'].shape
        # Get embeddings
        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16):
                if self.model_id== 'bert':
                    transformer_out = self.model.bert(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
                elif self.model_id== 'distbert':
                    transformer_out = self.model.distilbert(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
                elif self.model_id== 'roberta':
                    transformer_out = self.model.roberta(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
                elif 'gpt2' in self.model_id:
                    transformer_out = self.model.transformer(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
                else:# self.model_id in ['qwen7b','mistral','llama3']:
                    transformer_out = self.model.model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).last_hidden_state
            x_in = transformer_out.to(torch.float32)

        x_in_extended = x_in.repeat_interleave(self.mc_samples,dim=0)
        # x_in_extended = x_in if self.sampleC else x_in.repeat_interleave(self.mc_samples,dim=0)

        if self.verbose: print('\tx_in_extended',x_in.shape)
        # Encode
        x = self.enc(x_in)
        if self.verbose: print('\tz_mu_logvar',x.shape)

        # Reparametrize + Decode
        dim3 = 1 if self.sampleC else self.mc_samples
        z_mu = x[:,:,:self.lat_dim].unsqueeze(2).expand(bsz,bln,dim3,-1)
        z_log_var = x[:,:,self.lat_dim:].unsqueeze(2).expand(bsz,bln,dim3,-1)
        z = z_mu + torch.exp(0.5 * z_log_var) * torch.randn_like(z_log_var)
        z_mu = z_mu[:,:,0,:].squeeze(); z_log_var = z_log_var[:,:,0,:].squeeze()
        # Set MC samples as extra data entries
        z = z.permute(0,2,1,3).reshape(bsz*dim3,bln,self.lat_dim)
        if self.verbose: print('\tz',z.shape)

        # Decode
        x = self.dec(z)

        # Sample output of the decoder
        x_mu = None; x_log_var = None
        if self.sampleC:
            if self.verbose: print('\teps_mu_logvar',x.shape)
            x_mu = x[:,:,:self.emb_dim].unsqueeze(2).expand(bsz,bln,self.mc_samples,-1).permute(0,2,1,3).reshape(bsz*self.mc_samples,bln,-1)
            x_log_var = x[:,:,self.emb_dim:].unsqueeze(2).expand(bsz,bln,self.mc_samples,-1).permute(0,2,1,3).reshape(bsz*self.mc_samples,bln,-1)
            x = x_mu + torch.exp(0.5 * x_log_var) * torch.randn_like(x_log_var)
            # x_mu = x_mu[:,:,0,:].squeeze(); x_log_var = x_log_var[:,:,0,:].squeeze()
        if self.verbose: print('\teps',x.shape)

        x_out = x + x_in_extended
        if self.verbose: print('\tc_t+eps',x_out.shape)

        # Get outputs using the input attention mask
        if self.model_id == 'bert':
            logits = self.model.cls(x_out)
        elif self.model_id == 'distbert':
            logits = self.model.vocab_transform(x_out)
            logits = self.model.activation(logits)
            logits = self.model.vocab_layer_norm(logits)
            logits = self.model.vocab_projector(logits)
        else:
            logits = self.model.lm_head(x_out)
        # GEMMA4 has a logit transformation after the LM_HEAD
        soft_cap = getattr(self.model.config,'final_logit_softcapping',None)
        if soft_cap is not None and soft_cap > 0:
            logits = soft_cap * torch.tanh(logits/soft_cap)
        
        # TAKE CARE OF THE MARKOV SAMPLES
        embeds_i = x_in_extended
        embeds_o = x_out

        # APPLY TEMPERATURE SCALING JUST IN CASE
        if (self.trn_spcs['train_temp'] or self.log_temperature.item()!=0): 
            logits = logits * torch.exp(-self.log_temperature)

        # Average logits in probability space -> maintain number of samples
        V = logits.shape[-1]
        logp = torch.log_softmax(logits.float(), dim=-1).view(bsz,self.mc_samples,bln,V)
        logits = torch.logsumexp(logp,dim=1) - math.log(self.mc_samples)
        # Select embeddings
        embeds_i = embeds_i[::self.mc_samples]
        embeds_o = embeds_o[::self.mc_samples]
        if x_mu is not None:
            x_mu = x_mu[::self.mc_samples]
            x_log_var = x_log_var[::self.mc_samples]

        if self.verbose: print('\tlog',logits.shape)
        if self.verbose: print('\tembI',embeds_i.shape)
        if self.verbose: print('\tembO',embeds_o.shape)
        return SimpleNamespace(logits=logits,
                               z_mu=z_mu,z_log_var=z_log_var,
                               x_mu=x_mu,x_log_var=x_log_var,
                               embedIN=embeds_i,embedOUT=embeds_o,)

    def trainConfig(self,epochs_rec,epochs_cal,trn_function,stop_metric,memory,trainT,val_spacing,val_batches):
        # Record training specifications for later reference
        self.trn_spcs['epochs_rec'] = epochs_rec
        self.trn_spcs['epochs_cal'] = epochs_cal
        self.trn_spcs['trn_function'] = trn_function
        self.trn_spcs['stop_function'] = stop_metric
        self.trn_spcs['memory'] = memory
        self.trn_spcs['train_temp'] = trainT
        self.trn_spcs['val_spacing'] = val_spacing
        self.trn_spcs['val_batches'] = val_batches

    def configID(self):
        ident = 'vaeLLM md_%s ds_%s lat_%d lr_%d'%(self.model_id,self.ddbb_id,self.lat_dim,np.log10(1/self.learning_r))
        if self.trn_spcs['epochs_cal'] != -1:
            ident += ' epRC_%d epCL_%d trnF_%s stpF_%s mem_%d depth_%d smp_%s mc_%d beta_%d tmp_%s valSP_%d valBT_%d'%(self.trn_spcs['epochs_rec'],self.trn_spcs['epochs_cal'],
                                                                                        self.trn_spcs['trn_function'],self.trn_spcs['stop_function'],
                                                                                        self.trn_spcs['memory'],self.v_depth,['Z','C'][self.sampleC],
                                                                                        self.mc_samples,np.log10(1/self.beta),['OUT','IN'][self.trn_spcs['train_temp']],
                                                                                        self.trn_spcs['val_spacing'],self.trn_spcs['val_batches'])
        return ident
    
    def kld(self,z_mu,z_log_var):
        return torch.clamp(-0.5 * torch.mean(torch.sum(1 + z_log_var - z_mu.pow(2) - z_log_var.exp(), dim=-1), dim=None),min=0.0)

    def outputTensors(self,batch):
        batch = {k: v.to(self.device) for k, v in batch.items()}
        outputs = self(**batch)
        inputs = batch["input_ids"]
        labels = batch['labels']
        if labels.shape[0] != outputs.logits.shape[0]: # markov sampling -> clone labels
            inputs = inputs.repeat_interleave(self.mc_samples,dim=0)
            labels = labels.repeat_interleave(self.mc_samples,dim=0)

        if LLMinfo().prediction_method[self.model_id] == 'mlm':
            idx = torch.where(inputs == self.tokenizer.mask_token_id)
            labels = labels[idx[0], idx[1]].detach()
            select = lambda t: None if t is None else t[idx[0], idx[1], :]
        else:
            idx = torch.where(labels[:,1:]!=-100)
            labels = labels[:,1:][idx[0], idx[1]].detach()
            select = lambda t: None if t is None else t[:,:-1][idx[0], idx[1], :]

        return SimpleNamespace(embeds_i=select(outputs.embedIN),
                               embeds_o=select(outputs.embedOUT),
                               z_mu=outputs.z_mu,
                               z_log_var=outputs.z_log_var,
                               x_mu=select(outputs.x_mu),
                               x_log_var=select(outputs.x_log_var),
                               logits=select(outputs.logits),
                               labels=labels,)
    
    def beta_ann(self,epoch):
        beta_cycles = 20
        epochs = self.trn_spcs['epochs_cal']
        # Apply annealing only when you have enough room
        if epochs < beta_cycles:
            return self.beta
        else:
            beta_range = int(epochs/beta_cycles)
            # return 1 - (epoch%beta_range)/beta_range
            return self.beta*(epoch%beta_range)/beta_range

    def trainstep(self,batch,epoch):
        """
        Single step through the model and metric computation
        """        
        # Pass through model
        outputs = self.outputTensors(batch)

        # Get metrics
        mse_criterion = nn.MSELoss().to(self.device)
        nll_criterion = nn.CrossEntropyLoss().to(self.device)

        # Loss function
        if self.sampleC:
            if self.verbose: print(outputs.x_mu.shape,outputs.x_log_var.shape,outputs.embeds_i.shape)
            mse = nn.functional.gaussian_nll_loss(outputs.x_mu+outputs.embeds_i,outputs.embeds_i,var=outputs.x_log_var.exp(),reduction='none').sum(dim=-1).mean()
        else:
            mse = mse_criterion(outputs.embeds_i,outputs.embeds_o)
        kld = self.kld(outputs.z_mu,outputs.z_log_var)
        nll = nll_criterion(outputs.logits,outputs.labels)
        beta = self.beta_ann(epoch)
        elb = (beta*kld + (1-beta)*nll)

        if self.trn_spcs['trn_function'] == 'mse':
            loss = mse
        elif self.trn_spcs['trn_function'] == 'nll':
            loss = nll
        elif self.trn_spcs['trn_function'] == 'kld':
            loss = kld
        elif self.trn_spcs['trn_function'] == 'elb':
            loss = elb
        
        # Log
        self.lgs['train']['mse'].append((torch.norm(outputs.embeds_i-outputs.embeds_o, dim=-1) / torch.norm(outputs.embeds_i, dim=-1)).mean().item())
        self.lgs['train']['nll'].append(nll.item())
        self.lgs['train']['kld'].append(kld.item())
        self.lgs['train']['elb'].append(elb.item())
        self.lgs['train']['tmp'].append(self.log_temperature.exp().item())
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
        nll_sum, kld_sum, mse_sum, n_tok = 0., 0., 0., 0
        nll_criterion = nn.CrossEntropyLoss(reduction='sum')
        with torch.no_grad():
            for _ in range(self.trn_spcs['val_batches']):
                out = self.outputTensors(next(val_iter))
                p = torch.softmax(out.logits, dim=1)
                conf.append(p.max(dim=1)[0])
                corr.append((p.argmax(dim=1) == out.labels).int())
                nb = len(out.labels)
                nll_sum += nll_criterion(out.logits, out.labels).item()
                kld_sum += self.kld(out.z_mu, out.z_log_var).item() * nb
                mse_sum += (torch.norm(out.embeds_i-out.embeds_o, dim=-1) / torch.norm(out.embeds_i, dim=-1)).sum().item()
                n_tok += nb
        conf = torch.cat(conf); corr = torch.cat(corr)
        nll = nll_sum/n_tok; kld = kld_sum/n_tok; beta = self.beta_ann(epoch)
        self.lgs['valid']['nll'].append(nll)
        self.lgs['valid']['kld'].append(kld)
        self.lgs['valid']['mse'].append(mse_sum/n_tok)
        self.lgs['valid']['elb'].append(beta*kld + (1-beta)*nll)
        self.lgs['valid']['acc'].append(corr.float().mean().item())
        self.lgs['valid']['ece'].append(calibre4ECE(torch.vstack((conf, corr)), n_bins=11))
        self.lgs['valid']['tmp'].append(self.log_temperature.exp().item())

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

    def trainloop(self,trn_loader,val_loader=None,epochs_cal=-1,trn_function='elb',
                  stop_metric='ece',memory=100,deactivate_earlyStop=True,use_scheduler=True,
                  beta=1.,trainT=False,val_spacing=20,val_batches=4):
        """
        Loop for training the model with early stopping
        """

        # Sanity checks
        if stop_metric not in self.metrics:
            raise Exception('Invalid stop_function identifier -> cannot log training optima')
        if val_spacing < val_batches:
            raise Exception('Should not run more batches for validation than for training, we are trying to save time raise: spacing spacing or lower valbatches')

        # Introduce training configuration
        self.trainConfig(0,epochs_cal,trn_function,stop_metric,memory,trainT,val_spacing,val_batches)
        self.val_steps = []

        # Loaders
        trn_iter = cycle(trn_loader)
        if val_loader is not None: val_iter = cycle(val_loader)
        # progress_bar = tqdm(range(epochs_cal),'Train batches',position=2,leave=False)

        # Optimizer
        self._build_optimizer(epochs_cal,use_scheduler,trainT)
        # Train loop
        continue_loop = True
        ee = -1
        while ee < epochs_cal-1 and continue_loop:
            ee += 1
            if self.verbose: print('Epoch %d/%d - train'%(ee+1,epochs_cal))
            # Trainset
            self.trainstep(next(trn_iter),ee)
            # Validset
            continue_loop = True
            if val_loader is not None:
                if ee%self.trn_spcs['val_spacing'] == 0 or ee == epochs_cal-1:
                    if self.verbose: print('Epoch %d/%d - valid'%(ee+1,epochs_cal))
                    self.validstep(val_iter,ee)
                    # self.trainstep(next(val_iter),'valid',ee)
                    self.val_steps.append(ee)
                    continue_loop = self.earlystop(ee)
            else: continue_loop = self.earlystop(ee,trainset=True)
            continue_loop = True if deactivate_earlyStop else continue_loop
            # progress_bar.update(1 if continue_loop else progress_bar.total - progress_bar.n)
        self.load_state_dict(self.best['model'],strict=False)

    def _build_optimizer(self,n_steps,use_scheduler,trainT):
        params_noT = [p for n, p in self.named_parameters() if p.requires_grad and n != 'log_temperature']
        groups = [{'params': params_noT, 'lr': self.learning_r}]
        # T only gets gradients when logits are computed
        self.log_temperature.requires_grad = False
        if trainT:
            self.log_temperature.requires_grad = True
            groups.append({'params': [self.log_temperature], 'lr': 1e-4})
        self.optimizer = optim.AdamW(groups); self.scheduler = None
        if use_scheduler:
            self.scheduler = get_cosine_schedule_with_warmup(self.optimizer,num_warmup_steps=int(0.1*n_steps),num_training_steps=n_steps)

    def _precisions(self):
        self.model.to(torch.float16)
        for name, param in self.named_parameters():
            if name.startswith(self.trainLayers()):
                param.data = param.data.to(torch.float32)
        self.enc.to(torch.float32)
        self.dec.to(torch.float32)
    
    def thaw_decoder(self):
        if self.model_id == 'bert':
            for param in self.model.cls.predictions.parameters(): param.requires_grad = True
            self.model.bert.embeddings.word_embeddings.weight.requires_grad = False # make sure
        elif self.model_id == 'distbert':
            for _,param in [(nn,pp) for nn,pp in self.model.named_parameters() if 'vocab_' in nn]: param.requires_grad = True
        else:# self.model_id in ['gpt2','distilgpt2','roberta','qwen7b','gemma4']:
            for param in self.model.lm_head.parameters(): param.requires_grad = True

    def test(self,tst_loader):
        """
        Evaluate a test batch
        """
        batch = next(cycle(tst_loader))
        # Pass into model
        with torch.no_grad():
            outputs = self.outputTensors(batch)
        # Get metrics
        mse_criterion = nn.MSELoss().to(self.device)
        nll_criterion = nn.CrossEntropyLoss().to(self.device)

        # Loss function
        mse = float(mse_criterion(outputs.embeds_i,outputs.embeds_o).item())
        kld = float(self.kld(outputs.z_mu,outputs.z_log_var).item())
        nll = float(nll_criterion(outputs.logits,outputs.labels).item())
        elb = self.beta*kld + nll

        acc = np.round(100*float((torch.argmax(outputs.logits,dim=1) == outputs.labels).detach().int().cpu().numpy().mean()),3).item()
        ece = float(calibre23(torch.vstack((torch.max(nn.Softmax(dim=1)(outputs.logits),dim=1)[0].detach().cpu(),
                                                            (torch.argmax(outputs.logits,dim=1) == outputs.labels).detach().cpu().int())).numpy(),
                                                n_bins=11)[2])
        residual = ((outputs.embeds_o-outputs.embeds_i).norm(dim=-1)/outputs.embeds_i.norm(dim=-1)).mean()
        return {'mse':mse,'kld':kld,'nll':nll,'elb':elb,'acc':acc,'ece':ece,'rsd':residual}
    
    def plotMetrics(self,metric=None,in_subplot=False,n_smooth=10,tittle='',pth='',ref_metric=None,plot_cos=False):
        # Sanity checks
        plot_val = len(self.lgs['valid']['nll'])>0
        dsets = ['train','valid'] if plot_val else ['train']

        # Plot a single metric or every single one
        plot_metrics = self.metrics if metric is None else [metric]
        # if not plot_cos: plot_metrics = [pp for pp in plot_metrics if pp != 'cos']
        if not in_subplot: # maybe we want just a plot for an external subplot
            plt.figure(figsize=(16,3))
        c_dict = {'train':'b','valid':'g','best':'m'}
        for ii,mm in enumerate(plot_metrics):
            # define ranges to plot
            plt.subplot(2,4,ii+(1 if ii<3 else 2))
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
                # if dset == 'train':
                #     aux_smooth = np.min([n_smooth,len(self.lgs[dset][mm])])
                # else:
                #     aux_smooth = np.min([int(n_smooth/self.trn_spcs['val_spacing']),len(self.lgs[dset][mm])])
                sparse = dset == 'valid' or mm == 'ece'
                aux_smooth = max(1, n_smooth//self.trn_spcs['val_spacing']) if sparse else n_smooth
                aux_smooth = int(min(aux_smooth, len(yy)))
                plot_fnc = plt.semilogy if mm=='mse' else plt.plot
                plot_fnc(x_idx,yy,c=c_dict[dset],alpha=0.3)
                lg_smooth = aggregate(yy,aux_smooth)
                plot_fnc(x_idx[::aux_smooth][:len(lg_smooth)],lg_smooth,c=c_dict[dset],alpha=0.9)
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
            self.trn_spcs.setdefault('train_temp', False)
            for ds in self.lgs:
                self.lgs[ds].setdefault('tmp', [])


    def trainLayers(self):
        target_layers = ('enc.', 'dec.', 'log_temperature')
        head_layer = LLMinfo().lm_head[self.model_id]
        if isinstance(head_layer, str):
            target_layers += ('model.%s.'%head_layer,)
        elif isinstance(head_layer, (tuple, list)):
            target_layers += tuple('model.%s.'%hh for hh in head_layer)
        return target_layers

