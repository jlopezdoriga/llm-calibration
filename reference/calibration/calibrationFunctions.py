import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm
# import stanza
from models_classes.lexTokens import lexicalCategories as LexCat
from models_classes.llmMeta import LLMinfo
from models_classes.paths import Paths
from functions.plotFunctions import calPlotsis,handleTSC
from functions.miscellaneousFunctions import loadPKL
from functions.miscellaneousFunctions import rankVector,peakVector,statsVector

#%% CALIBRATION GENERATION ARRAYS
def calibre4ECE(conf_acc,percentile=False,n_bins=51):
    # Get the intervals for the confidence - accuracy plots --> 50 0.1-bins from 0 to 1
    # Assumes confidence on first row (or col) and accuracy in second
    conf_acc = conf_acc if conf_acc.shape[0]==2 else conf_acc.T
    conf_acc = conf_acc.float()
    if percentile:
        lms = torch.quantile(conf_acc[0,:],torch.linspace(0,1,n_bins,device=conf_acc.device))
    else:
        lms = torch.linspace(torch.min(conf_acc[0,:]),torch.max(conf_acc[0,:]),n_bins)
    lms[-1] += 1e-6 # To make sure that the sure predictions fall into the covered range
    # Rows:
    #   0: ordered value of confidence, 50 linearly spaced bin centers
    #   1: accuracy of each bin
    cf_ac_bn = torch.nan*torch.ones((2,len(lms)-1),device=conf_acc.device) 
    for ii in range(len(lms)-1):
        idx = (conf_acc[0,:]>=lms[ii]) & (conf_acc[0,:]<lms[ii+1])
        cf_ac_bn[0,ii] = 0.5*(lms[ii]+lms[ii+1])
        if idx.sum()>1:
            cf_ac_bn[1,ii] = conf_acc[1,idx].mean()
    idx = torch.where(torch.sum(torch.isnan(cf_ac_bn),0)==0)[0]
    if torch.sum(torch.isnan(torch.abs(torch.diff(cf_ac_bn,axis=0)))==False) > 0:
        ece = torch.nanmean(torch.abs(torch.diff(cf_ac_bn,axis=0))).item()
    else:
        ece = torch.nan
    return ece


#%% CONFIDENCE THRESHOLDS
def confidenceThreshold(conf_acc,zoom50=False,plot_histogram=False,percentile=True,pre_lms=None):
    """
    Detects transition from overconfidence to underconfidence with heuristic data exploration
    Split the results into confidence 200 bins, and get the point that has the most correct
    underconfident results on the right and overconfident results on the left
    Done by simply minimizing the amount of correct bins
    Input:
    - conf_acc: array with confidences and success (0/1)
    :param conf_acc: array with confidences and 0/1 for matches
    :param zoom50: use entire 0-1 array or only the 0-p50 confidence segment
    :param plot_histogram: switch for displaying the threshold in the histogram
    :param percentile: use an equally spaced histogram for the confidences or use the data 
                       distribution to generate a histogram with constant number of samples
                       per bin
    :param pre_lms: predefined confidence limits to override the computation
    """
    conf_acc = conf_acc if conf_acc.shape[1]==2 else conf_acc.T
    cf_ac_bn = calibre23(conf_acc,zoom50=zoom50,errors=False,percentile=percentile,n_bins=401,pre_lms=pre_lms)
    # Find the transition point that maximizes the correct assignments / minimizes wrong assignments
    dif = cf_ac_bn[1,:]-cf_ac_bn[0,:]
    threshold_error = np.zeros_like(dif)
    for ii in range(len(dif)):
        threshold_error[ii] = np.sum(dif[0:np.max([ii-1,0])] > 0) + \
                    np.sum(dif[np.min([ii+1,len(dif)]):] < 0)
    th_idx = np.argmin(threshold_error)
    th_val = cf_ac_bn[0,th_idx]
    th_per = np.mean(conf_acc[:,0]<th_val)*[1.,0.5][zoom50] # Adjust percentile to the real range of data
    
    if plot_histogram and th_idx > 0:
        idx = np.where(np.isnan(cf_ac_bn[0,:])==False)[0]
        idx = idx[idx!=th_idx]
        p_mn = np.min(cf_ac_bn[0,idx])
        p_mx = np.max(cf_ac_bn[0,idx])
        bar_width = cf_ac_bn[3,:]
        # if percentile:
        #     bar_width = cf_ac_bn[3,:]
        # else:
        #     bar_width = 0.65*np.min(np.abs(np.diff(cf_ac_bn[0,idx])))*np.ones_like(cf_ac_bn[0,:])

        plt.figure(figsize=(12,3))
        plt.plot(np.array([p_mn,p_mx]),np.array([p_mn,p_mx]),'r--')
        plt.bar(cf_ac_bn[0,:],cf_ac_bn[1,:],width=bar_width,facecolor='b',edgecolor='k',alpha=0.75); plt.title('Confidence-Accuracy')
        plt.bar(cf_ac_bn[0,th_idx],1,facecolor='m',edgecolor='k',alpha=0.75,width=bar_width[th_idx]); plt.title('Confidence-Accuracy')
        plt.ylabel('Accuracy'); plt.xlabel('Confidence')
        plt.xlim([p_mn-0.5*bar_width[0],0.5*bar_width[-1]+p_mx])
        plt.xticks([p_mn.round(3),th_val.round(3),p_mx.round(3)])
        plt.show()
    return th_idx, th_val, th_per

#%% LEXICAL CALIBRATION
def lexicalCalibre(tknzr,tkns,cnf,stanza_nlp=None,percentile=False,device='cuda',lexTokLUT=None,return_lex_tokens=False,omit_fragments=True,md_label=''):
    """
    Returns a pandas dataframe with the frequency of the lexical categories per confidence interval
    
    :param tknzr: Tokenizer used
    :param tkns: token ids for the masked tokens
    :param cnf: confidence values for those predictions for the masked token
    :param lexTokLUT: list of the lexical category of every single token
    :param omit_fragments: when considering the tokens to exclude those tokens that are not whole words
    :md_label: model identifier
    """
    # cnfs = cnf[:,tkns]
    if stanza_nlp is None and lexTokLUT is None:
      stanza_nlp = stanza.Pipeline('en', processors='tokenize,pos', use_gpu=True, pos_batch_size=3000)
      stanza_nlp.device = device   

    lms = np.linspace(0,1,51)
    if percentile:
        lms = np.percentile(cnf,lms*100)
    lms[-1] += 1e-8
    lxct = LexCat()
    lx = lxct.lexAll
    # Our DF contains the counts or frequency of each lexical category in each confidence bin and the limits of the bins of course
    lexCntr = pd.DataFrame(columns=['MIN','MAX'] + lx)
    lexCntr['MIN'] = lms[:-1] # Minimum confidence of bin
    lexCntr['MAX'] = lms[1:] # Maximum confidence of bin

    lexFrqn = lexCntr.copy() # This is the interesting one, the counts normalized per bin give us the frequency
    # Per token we will use stanza to obtain their lexical category, probably the longest process
    lex_cat = []
    for tt in tkns:
        # If we know the category of every token we can index our guide, 
        # otherwise we have to use a nlp pipeline to process each token
        if lexTokLUT is None:
            sentences = stanza_nlp(tknzr.decode(tt)).sentences
            if len(sentences)>0:
                lex_cat += [sentences[0].words[0].upos]
            else:
                lex_cat += ['X'] # Unknown category
        else:
            lex_cat += [lxct.num2lex(lexTokLUT[tt])]

    # Omit the tokens that are not entire words
    if omit_fragments:
        if len(md_label)==0:
            raise Exception('Cannot omit fragment tokens without a model identifier')
        tkns_d = [tknzr.decode(tt) for tt in tkns]
        x_idx = np.zeros_like(tkns)
        for it,tt in enumerate(tkns):
            tt_prx = tkns[it+1] if it+1<len(tkns) else tkns[it]
            tt_prv = tkns[it-1] if it>0 else tkns[it]
            # uu = tokenizer.decode(tt)
            # uu_prx = tokenizer.decode(tt_prx)
            uu = tkns_d[it]
            uu_prx = tkns_d[it+1] if it+1<len(tkns_d) else uu
            if LLMinfo().token_separator[md_label] == '#': # DONE
                if uu.startswith('#') or uu_prx.startswith('#'):
                    x_idx[it] = 1
            elif LLMinfo().token_separator[md_label] == '▁':
                if not(tt >= len(lexTokLUT) or 'PUNCT' in lxct.num2lex(lexTokLUT[[tt,tt_prv]])) and not uu.startswith('▁'):
                    x_idx[it] = 1
            else: # the blank space
                if ('PUNCT' not in lxct.num2lex(lexTokLUT[[tt,tt_prv]]) and not uu.startswith(' ')) and it>1: 
                    x_idx[it] = 1
                else:
                    if 'PUNCT' not in lxct.num2lex(lexTokLUT[[tt,tt_prx]]) and not uu_prx.startswith(' ') and it>=1:
                        x_idx[it] = 1
        for xx in np.where(x_idx)[0]:
            lex_cat[xx] = 'X'
    
    # Loop over the confidence bins
    for ii in range(len(lexCntr)): # The loop itself is not necessarily long
        idx = np.where(np.logical_and(cnf>=lexCntr.loc[ii,'MIN'], cnf<lexCntr.loc[ii,'MAX']))[0]
        cnts = np.unique_counts([lex_cat[jj] for jj in idx])
        for jj in range(len(cnts.values)):
            lexCntr.loc[ii,cnts.values[jj]] = cnts.counts[jj]
            lexFrqn.loc[ii,cnts.values[jj]] = cnts.counts[jj]/len(idx)
    pd.set_option('future.no_silent_downcasting', True)
    lexCntr = lexCntr.fillna(0)
    lexFrqn = lexFrqn.fillna(0)
    return lexCntr,lexFrqn,lex_cat if return_lex_tokens else lexCntr,lexFrqn

def normDF(dataf,cats):
    df_nrm = dataf[['MIN','MAX'] + cats]
    for ii in range(len(df_nrm)):
        df_nrm.loc[ii,cats] /= np.sum(df_nrm.loc[ii,cats])
    return df_nrm
    
def lexicalEquispacedCalibre(tknzr,tkns,cnf,mtch,csm,stanza_nlp=None,percentile=True,device='cuda',
                             lexTokLUT=None,omit_fragments=True,md_label='',plot_figures=False,
                             pre_lms=None,complete=False,brier=None,nll=None):
    """
    Returns a pandas dataframe with the frequency of the lexical categories per confidence interval
    
    :param tknzr: Tokenizer used
    :param tkns: token ids for the masked tokens
    :param cnf: confidence values for those predictions for the masked token
    :param lexTokLUT: list of the lexical category of every single token
    :param omit_fragments: when considering the tokens to exclude those tokens that are not whole words
    :param md_label: model identifier
    :param pre_lms: predefined confidence limits for calibration evaluation
    :param complete: add further calibration metrics to the dictionary -> brier, ESCE, AUROC
    :param brier: (y-p)**2 differences tracking for the brier score
    """
    if stanza_nlp is None and lexTokLUT is None:
        stanza_nlp = stanza.Pipeline('en', processors='tokenize,pos', use_gpu=True, pos_batch_size=3000)
        stanza_nlp.device = device

    # Define the limits for the entire confidence array
    if pre_lms is None:
        # lms = np.percentile(cnf,np.linspace(0,100,51)) if percentile else np.linspace(0,1,11)
        lms = np.percentile(cnf,np.linspace(0,100,51)) if percentile else np.linspace(0,1,51)
        lms[0] = 0
        lms[-1] += 1e-8
    else:
        lms = pre_lms
    lms_cfth = np.percentile(cnf,np.linspace(0,100,401)) if percentile else np.linspace(0,1,51)
    lms_cfth[-1] += 1e-8 # To make sure that the sure predictions fall into the covered range

    lxct = LexCat()

    # Per token we will use stanza to obtain their lexical category, probably the longest process
    lex_cat = []
    # If we know the category of every token we can index our guide, 
    # otherwise we have to use a nlp pipeline to process each token
    for tt in tkns:
        if lexTokLUT is None:
                sentences = stanza_nlp(tknzr.decode(tt)).sentences
                if len(sentences)>0:
                    lex_cat += lxct.lex2num([sentences[0].words[0].upos])
                else:
                    lex_cat += lxct.lex2num(['X']) # Unknown category
        else:
            lex_cat += [lexTokLUT[tt]]
    lex_cat = np.array(lex_cat)

    # Omit the tokens that are not entire words
    if omit_fragments:
        if len(md_label)==0:
            raise Exception('Cannot omit fragment tokens without a model identifier')
        try:
            tkns_d = [tknzr.decode(tt) for tt in tkns]
        except:
            print('cudiao')
            raise Exception('Unrecognized token ID')
        x_idx = np.zeros_like(tkns)
        for it,tt in enumerate(tkns):
            tt_prx = tkns[it+1] if it+1<len(tkns) else tkns[it]
            tt_prv = tkns[it-1] if it>0 else tkns[it]
            uu = tkns_d[it]
            uu_prx = tkns_d[it+1] if it+1<len(tkns_d) else uu
            if LLMinfo().token_separator[md_label] == '#': # DONE
                if uu.startswith('#') or uu_prx.startswith('#'):
                    x_idx[it] = 1
            elif LLMinfo().token_separator[md_label] == '▁':
                if not(tt >= len(lexTokLUT) or 'PUNCT' in lxct.num2lex(lexTokLUT[[tt,tt_prv]])) and not uu.startswith('▁'):
                    x_idx[it] = 1
            else: # the blank space
                if ('PUNCT' not in lxct.num2lex(lexTokLUT[[tt,tt_prv]]) and not uu.startswith(' ')) and it>1: 
                    x_idx[it] = 1
                else:
                    if 'PUNCT' not in lxct.num2lex(lexTokLUT[[tt,tt_prx]]) and not uu_prx.startswith(' ') and it>=1:
                        x_idx[it] = 1
        for xx in np.where(x_idx)[0]:
            lex_cat[xx] = lxct.lex2num('X')
    
    ####################################################
    model_dict = {}
    lx = ['Global'] + lxct.lexAll
    model_dict['Confidence'] = 0.5*np.diff(lms)+lms[:-1]
    model_dict['Bin width'] = np.diff(lms)
    smp_array = np.zeros((len(lx),len(lms)-1))
    acc_array = np.zeros((len(lx),len(lms)-1))
    csm_array = np.zeros((len(lx),len(lms)-1))
    ece_array = np.zeros((len(lx),))
    esce_array = np.zeros((len(lx),))
    thr_array = np.zeros((len(lx),))
    auc_array = np.zeros((len(lx),))
    brier_array = np.zeros((len(lx),))
    nll_array = np.zeros((len(lx),))
    lx_bar = tqdm(range(len(lx)),'Lexical calibration',position=3,leave=False)
    for ii,ll in enumerate(lx):
        idx = np.where(lex_cat == lxct.lex2num(ll))[0] if ll != 'Global' else np.arange(len(lex_cat))
        if len(idx) == 0:
            ece_array[ii] = esce_array[ii] = thr_array[ii] = auc_array[ii] = brier_array[ii] = nll_array[ii] = np.nan
            lx_bar.update(1)
            continue
        aux_conf = cnf[idx]
        aux_match = mtch[idx]
        aux_csm = csm[idx]
        aux_cnf_mat = np.vstack((aux_conf,aux_match))
        # get a calibration array
        cf_ac_bn,acc,ece,nece,esce = calibre23(aux_cnf_mat,pre_lms=lms,cosine_sim=aux_csm)
        acc_array[ii,:] = cf_ac_bn[1,:]
        smp_array[ii,:] = cf_ac_bn[2,:]
        csm_array[ii,:] = cf_ac_bn[4,:]
        ece_array[ii] = ece
        esce_array[ii] = esce
        thr_array[ii] = confidenceThreshold(aux_cnf_mat,pre_lms=lms_cfth)[2]
        auc_array[ii] = roc_auc_score(aux_match, aux_conf.astype(np.float32)) if len(np.unique(aux_match)) == 2 else np.nan  # only one class present, AUROC undefined
        brier_array[ii] = np.mean(brier[idx]) if brier is not None else np.nan
        nll_array[ii] = np.mean(nll[idx]) if nll is not None else np.nan

        if plot_figures:
            calPlotsis(cf_ac_bn,x_confidence=False,tittle=ll,colorr=lxct.color_dictionary[ll] if ll != 'Global' else 'k')
        lx_bar.update(1)
    if complete:
        for kk,vv in zip(['Accuracy','Samples','ECE','Threshold','Categories','Cosine similarity','AUROC','Brier','ESCE','NLL'],
                        [acc_array,smp_array,ece_array,thr_array,lx,csm_array,auc_array,brier_array,esce_array,nll_array]):
            model_dict[kk] = vv
    else:
        for kk,vv in zip(['Accuracy','Samples','ECE','Threshold','Categories','Cosine similarity'],
                        [acc_array,smp_array,ece_array,thr_array,lx,csm_array]):
            model_dict[kk] = vv
    return model_dict

def normECE(dc):
    # Confidence Calibration Error weighted by the value of the confidence at each bin
    return np.mean((np.abs(dc['Confidence']-dc['Accuracy'])/dc['Confidence']),axis=1)

def tscaleMetrics(pths,r_pth=Paths().results,complete=False):
    # Load calibration results from path list into matrix of metrics with id list
    mtrcs = []
    id_lst = []
    for mm in pths:
        md_cl = loadPKL(r_pth + mm)
        t_sc = 'none' if 'tsc' not in mm else mm.split(' ')[-1].replace('.pkl','').replace('tsc_','')
        id_lst += ['md_%s ds_%s ts_%s'%(mm.split(' ')[1].replace('mdl_',''),mm.split(' ')[2].replace('dt_',''),t_sc)]
        # Results weighted by sample number, excluding nans
        idx = np.isnan(md_cl['Samples'])==False
        smp = md_cl['Samples']*idx
        acc = np.sum(md_cl['Accuracy']*idx*smp,axis=1)/np.sum(smp,axis=1)
        csm = np.nan
        if 'Cosine similarity' in md_cl.keys():
            csm = np.sum(md_cl['Cosine similarity']*idx*smp,1)/np.sum(smp,1)
        ece = md_cl['ECE']
        thr = md_cl['Threshold']
        mtrcs += [np.vstack([acc,ece,csm,thr])]
    mtrcs = np.dstack(mtrcs).transpose([2,1,0]) if len(pths)>0 else np.zeros((1,18,4))
    mtrcs = mtrcs if complete else mtrcs[:,0,:]
    return mtrcs, id_lst

def calibrationReference(md_id,ds_id,ts_id='none',ts_list=False,mt_list=False):
    r_pth = Paths().parent + 'calibration/references/'
    ts_id = ts_id if isinstance(ts_id,list) else [ts_id]
    metrics = [] if ts_list else {}
    for tt in ts_id:
        pp = loadPKL(r_pth + '%s_%s'%(md_id,ds_id,) + ['','_%s'%tt][tt!='none'])
        mets = pp[list(pp.keys())[np.argmax([int(kk.split(' ')[0].replace('bn_','')) for kk in pp.keys()])]]
        if not mt_list:
            mets = {['nll','acc','ece'][ii]:rr for ii,rr in enumerate(mets)}
        if ts_list:
            metrics.append(mets)
        else:
            metrics[tt] = mets
    return metrics


def rankCalibrationMethod(mtrcs,mt_id,save_pth=None,implicitT=True,baseviper=False,viper=False,ranking=True,alpha=0.05):
    mtrcs_all = mtrcs
    mtrcs = mtrcs.mean(axis=-1)
    cols = 4
    plt.figure(figsize=(15,7))
    for cmp_methods in range(3):
        tscs = np.unique([mm.split(' ')[2].replace('ts_','') for mm in mt_id])
        acc_counter = {kk:0 for kk in tscs}
        ece_counter = {kk:0 for kk in tscs}
        brr_counter = {kk:0 for kk in tscs}
        auc_counter = {kk:0 for kk in tscs}
        n_exp = len(np.unique([mm.split(' ')[0] for mm in mt_id]))*len(np.unique([mm.split(' ')[1] for mm in mt_id]))
        for mdl in np.unique([mm.split(' ')[0] for mm in mt_id]):
            for ds in np.unique([mm.split(' ')[1] for mm in mt_id]):
                idx = np.where([(mdl + ' ' + ds) in mm for mm in mt_id])[0]
                val = mtrcs[idx,:]
                nms = mt_id[idx]
                val_all = mtrcs_all[idx,:]
                if cmp_methods == 0: # Return maximum and minimum
                    if ranking:
                        acc_ord = 1 + rankVector(val[:,0],True)
                        ece_ord = 1 + rankVector(val[:,1],False)
                        auc_ord = 1 + rankVector(val[:,2],True)
                        brr_ord = 1 + rankVector(val[:,3],False)
                    else: # Return peak
                        acc_ord = peakVector(val[:,0],True)
                        ece_ord = peakVector(val[:,1],False)
                        auc_ord = peakVector(val[:,2],True)
                        brr_ord = peakVector(val[:,3],False)
                elif cmp_methods == 1: # Return position
                    if ranking:
                        acc_ord = 1 + statsVector(val_all[:,0,:],True, count=True,wilcox=False,alpha=alpha)
                        ece_ord = 1 + statsVector(val_all[:,1,:],False,count=True,wilcox=False,alpha=alpha)
                        auc_ord = 1 + statsVector(val_all[:,2,:],True, count=True,wilcox=False,alpha=alpha)
                        brr_ord = 1 + statsVector(val_all[:,3,:],False,count=True,wilcox=False,alpha=alpha)
                    else:
                        acc_ord = statsVector(val_all[:,0,:],True, count=False,wilcox=False,alpha=alpha)
                        ece_ord = statsVector(val_all[:,1,:],False,count=False,wilcox=False,alpha=alpha)
                        auc_ord = statsVector(val_all[:,2,:],True, count=False,wilcox=False,alpha=alpha)
                        brr_ord = statsVector(val_all[:,3,:],False,count=False,wilcox=False,alpha=alpha)
                elif cmp_methods == 2: # Return position
                    if ranking:
                        acc_ord = 1 + statsVector(val_all[:,0,:],True, count=True,wilcox=True,alpha=alpha)
                        ece_ord = 1 + statsVector(val_all[:,1,:],False,count=True,wilcox=True,alpha=alpha)
                        auc_ord = 1 + statsVector(val_all[:,2,:],True, count=True,wilcox=True,alpha=alpha)
                        brr_ord = 1 + statsVector(val_all[:,3,:],False,count=True,wilcox=True,alpha=alpha)
                    else:
                        acc_ord = statsVector(val_all[:,0,:],True, count=False,wilcox=True,alpha=alpha)
                        ece_ord = statsVector(val_all[:,1,:],False,count=False,wilcox=True,alpha=alpha)
                        auc_ord = statsVector(val_all[:,2,:],True, count=False,wilcox=True,alpha=alpha)
                        brr_ord = statsVector(val_all[:,3,:],False,count=False,wilcox=True,alpha=alpha)

                for ii in range(len(acc_ord)):
                    tsc = nms[ii].split(' ')[-1].replace('ts_','')
                    acc_counter[tsc] += acc_ord[ii]/n_exp
                    ece_counter[tsc] += ece_ord[ii]/n_exp
                    brr_counter[tsc] += brr_ord[ii]/n_exp
                    auc_counter[tsc] += auc_ord[ii]/n_exp
        # Normalize -> important for the victories version
        methods = []
        # methods = ['LAD','glbLAD']
        if baseviper: methods += ['VAZ']
        if viper: methods += ['glbVAZ']
        if implicitT: methods += ['VTZ']
        methods += ['DTZ']
        methods = np.concatenate((['none','glb','plt','vct','ats'],methods))
        bin_width = 0.95/len(methods)
        offsets = {kk:ii*bin_width for ii,kk in enumerate(methods)}
        for tt in methods:
            for ii,cc in enumerate([acc_counter,ece_counter,brr_counter,auc_counter]):
                if tt in cc.keys():
                    plt.subplot(3,4,cmp_methods*4 + ii + 1)
                    plt.bar(offsets[tt],cc[tt],width=bin_width,edgecolor='k',facecolor=LLMinfo().tsc_color[tt],hatch=LLMinfo().tsc_hatch[tt])
                    if ranking: plt.ylim([0,len(methods)+0.5])
                    else: plt.yticks(np.unique(list(cc.values())))
                    plt.title('%s %s %s'%(['Best','Ranking'][ranking],['Mean','tTest','Wilcoxon'][cmp_methods],['ACC','ECE','Brier','AUROC'][ii]))
        plt.subplot(3,4,1); plt.ylabel(['Best','Ranking'][ranking] + ' Position')
        plt.subplot(3,4,1+4); plt.ylabel('tTest ' + ['Best','Ranking'][ranking] + ' Position')
        plt.subplot(3,4,1+8); plt.ylabel('Wilcoxon ' + ['Best','Ranking'][ranking] + ' Position')
    plt.subplot(3,4,2*4)
    plt.tight_layout()
    plt.legend(handles=handleTSC(),handleheight=1,loc='center left', bbox_to_anchor=(1, 1.2))
    # plt.show()
    if save_pth is not None:
        plt.savefig(save_pth + 'ranking')

def exclude_methods(mtrcs,mt_id,lst,stds=None,include=False):
    if include: # Include models in list
        idx = np.where([np.isin(mm.split(' ')[-1].replace('ts_',''),lst) for mm in mt_id])[0]
        return [mtrcs[idx,:],mt_id[idx]] if stds is None else [mtrcs[idx,:],mt_id[idx],stds[idx,:]]
    else: # Remove the models from list
        idx = np.where([not np.isin(mm.split(' ')[-1].replace('ts_',''),lst) for mm in mt_id])[0]
        return [mtrcs[idx,:],mt_id[idx]] if stds is None else [mtrcs[idx,:],mt_id[idx],stds[idx,:]]


def tscaleMetricSeed(pths,r_pth=Paths().results,complete=False,n_seeds=0):
    mtrcs = []
    stds = []
    id_lst = []
    for mm in pths:
        md_cl_seed = loadPKL(r_pth + mm)
        t_sc = 'none' if 'tsc' not in mm else mm.split(' ')[-1].replace('.pkl','').replace('tsc_','')
        id_lst += ['md_%s ds_%s ts_%s'%(mm.split(' ')[1].replace('mdl_',''),mm.split(' ')[2].replace('dt_',''),t_sc)]
        # Results weighted by sample number, excluding nans
        if n_seeds == 0:
            kys = [2,75,451,1331,23312,4,80,500,2000,25000]
        elif n_seeds == 1:
            kys = [2,75,451,1331,23312]
        elif n_seeds == 2:
            kys = [4,80,500,2000,25000]
        aux_met = np.zeros((len(kys),5,18))
        for ii,ss in enumerate(kys):
            if 'seed%d'%ss not in md_cl_seed.keys(): print(md_cl_seed.keys())
            md_cl = md_cl_seed['seed%d'%ss]
            idx = np.isnan(md_cl['Accuracy'])==False
            smp = md_cl['Samples']*idx
            acc_nan = np.where(idx, md_cl['Accuracy'], 0) # Where the mask is False, 0 is inputted
            acc = np.sum(acc_nan*smp,axis=1)/np.sum(smp,axis=1)
            # csm = acc
            # if 'Cosine similarity' in md_cl.keys():
            #     csm = np.sum(md_cl['Cosine similarity']*idx*smp,1)/np.sum(smp,1)
            ece = md_cl['ECE']
            # thr = md_cl['Threshold']
            auc = md_cl['AUROC']
            brier = md_cl['Brier']
            esce = md_cl['ESCE']
            # aux_met[ii,:,:] = np.vstack([acc,ece,csm,thr,auc,brier,esce])
            aux_met[ii,:,:] = np.vstack([acc,ece,auc,brier,esce])
        mtrcs += [np.mean(aux_met,0)]
        stds += [np.std(aux_met,0)]
    mtrcs = np.dstack(mtrcs).transpose([2,1,0]) if len(pths)>0 else np.zeros((1,18,5))
    mtrcs = mtrcs if complete else mtrcs[:,0,:]
    stds = np.dstack(stds).transpose([2,1,0]) if len(pths)>0 else np.zeros((1,18,5))
    stds = stds if complete else stds[:,0,:]
    return mtrcs,stds,id_lst

def tscaleMetricSeedAll(pths,r_pth=Paths().results,n_seeds=0): 
    mtrcs = []
    id_lst = []
    for mm in pths:
        md_cl_seed = loadPKL(r_pth + mm)
        t_sc = 'none' if 'tsc' not in mm else mm.split(' ')[-1].replace('.pkl','').replace('tsc_','')
        id_lst += ['md_%s ds_%s ts_%s'%(mm.split(' ')[1].replace('mdl_',''),mm.split(' ')[2].replace('dt_',''),t_sc)]
        # Results weighted by sample number, excluding nans
        if n_seeds == 0:
            kys = [2,75,451,1331,23312,4,80,500,2000,25000]
        elif n_seeds == 1:
            kys = [2,75,451,1331,23312]
        elif n_seeds == 2:
            kys = [4,80,500,2000,25000]
        aux_met = np.zeros((len(kys),5))
        for ii,ss in enumerate(kys):
            md_cl = md_cl_seed['seed%d'%ss]
            idx = np.isnan(md_cl['Accuracy'])==False
            smp = md_cl['Samples']*idx
            acc_nan = np.where(idx, md_cl['Accuracy'], 0) # Where the mask is False, 0 is inputted
            acc = np.sum(acc_nan*smp,axis=1)/np.sum(smp,axis=1)
            # csm = acc
            # if 'Cosine similarity' in md_cl.keys():
            #     csm = np.sum(md_cl['Cosine similarity']*idx*smp,1)/np.sum(smp,1)
            ece = md_cl['ECE']
            # thr = md_cl['Threshold']
            auc = md_cl['AUROC']
            brier = md_cl['Brier']
            esce = md_cl['ESCE']
            aux_met[ii,:] = np.vstack([acc,ece,auc,brier,esce])[:,0]
        mtrcs += [np.expand_dims(aux_met,0)]
    mtrcs = np.vstack(mtrcs).transpose([0,2,1]) if len(pths)>0 else np.zeros((1,10,5))
    return mtrcs,id_lst