import os
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import pickle
from tqdm.auto import tqdm
import time
import torch
import random
from scipy import stats
from statsmodels.stats.multitest import multipletests

def savePKL(my_dic,pth):
    with open(pth.replace('.pkl','') + '.pkl', 'wb') as f:
        pickle.dump(my_dic, f, protocol=pickle.HIGHEST_PROTOCOL)

def loadPKL(pth):
    with open(pth.replace('.pkl','') + '.pkl', 'rb') as f:
        my_dic = pickle.load(f)
    return my_dic

def check_dir(pth):
    if not os.path.exists(pth):
        os.mkdir(pth)

def plint(lst):
    for ii,jj in enumerate(lst):
        print(ii,jj)

def files(pth,description='',suffix='',rtrn=False):
    print('---------------------------------------------------------------------------------------------------------\n%s'%description)
    pth = pth if pth.endswith('/') else pth + '/'
    fls = os.listdir(pth)
    if len(suffix) > 0:
        fls = [uu for uu in fls if uu.endswith(suffix)]
    else:
        lst = [uu.replace('_met.npz','').replace('_mod.pth','').replace('_enc.npz','') for uu in fls]
        fls = [fls[uu] for uu in np.unique(lst, return_index=True)[1].tolist()]
    df = pd.DataFrame(columns=['path','file','time'])
    df['path'] = fls
    df['file'] = fls
    for ii,mod in enumerate(fls):
        # For the purpose of this function, both ctime and mtime do the same
        dt = datetime.fromtimestamp(os.stat(pth + mod).st_ctime, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        # df.loc[ii,'path'] = mod.replace('_met.npz','').replace('_mod.pth','').replace('_enc.npz','')
        df.loc[ii,'file'] = mod.replace('_met.npz','').replace('_mod.pth','').replace('_enc.npz','')
        df.loc[ii,'time'] = dt
    df = df.sort_values('time', ascending=False).reset_index(drop=True)
    print(df[['file','time']])
    if rtrn:
        # return df['path'].to_list()
        return df

def str2lst(lst):
    """
    Ensures that the input is a list, sometimes passing a single element makes the list a 
    np.ndarray or a sting and we want to ensure we still have a list for iterating, even
    if it only has a single element
    
    :param lst: possible list
    """
    return lst if isinstance(lst,list) else [lst]

def printTime(start_time, end_time, indent=''):
    elapsed = end_time-start_time
    if elapsed < 1:
        print(indent + ': %.4fs' %elapsed)
    elif elapsed < 60:
        print(indent + ': %ds' %elapsed)
    elif elapsed < 3600:
        mins = int(elapsed/60)
        print(indent + ': %d\'%ds' %(mins, elapsed - 60*mins))
    elif elapsed < 3600*24:
        hours = int(elapsed/3600)
        mins = int(elapsed/60) - 60*hours
        print(indent + ': %dh %d\'%ds' %(hours, mins, int(elapsed - 60*mins - 3600*hours)))
    else:
        days = int(elapsed/(3600*24))
        hours = int(elapsed/3600) - 24*days
        mins = int(elapsed/60) - 60*hours - 60*24*days
        print(indent + ': %dd %dh %d\'%ds' %(days, hours, mins, int(elapsed - 60*mins - 3600*hours - 3600*24*days)))

def addEntry(val,key:str,pth,return_dic:bool=False,save_dic:bool=True):
    """
    Introduces values into dictionary (loads/creates)

    :param val: value to introduce
    :param key: key of the dictionary
    :param pth: path of the dictionary to load
    :param return_dic=False: switch to return the updated dictionary
    :param save_dic=True: switch to store the updated dictionary
    """
    if os.path.exists(pth):
        dic = loadPKL(pth)
    else:
        dic = {}
    dic[key] = val
    if savePKL:
        savePKL(dic,pth)
    if return_dic:
        return dic

def lists2list(lst):
    lst = lst if isinstance(lst,list) else list(lst)
    new_list = []
    for ll in lst:
        new_list += ll
    return new_list

def aggregate(vec,n_agg):
    N = len(vec)
    vec_sm = np.zeros((int(np.ceil(N/n_agg))))
    for ii in range(len(vec_sm)):
        vec_sm[ii] = np.mean(vec[ii*n_agg:np.min([(ii+1)*n_agg,len(vec)])])
    return vec_sm

def promptABCD(ds):
    choices = ["A", "B", "C", "D"]
    prompts = []
    for kk in range(len(ds)):
        qa = ds[kk]
        prompt = 'Question: %s\n'%qa['question']
        for ii in range(len(qa['choices'])):
            prompt += '%s. %s\n'%(choices[ii],qa['choices'][ii])
        prompt += 'Answer:'
        prompts += [prompt]
    return prompts

def seed_worker(worker_id):
    """Ensures deterministic behavior inside PyTorch DataLoader workers."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def invert_dictionary(dc):
    return {vv:kk for kk,vv in dc.items()}


def set_seed(seed: int = 42, deterministic:bool=True):
    """
    Sets seeds across Python, NumPy, PyTorch CPU, PyTorch GPU, and CUDA backends
    to ensure full deterministic behavior.
    """
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8') # only effective if CUDA is not initialized yet

    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Multi-GPU setup
    
    # Enforce deterministic algorithm behavior in PyTorch/cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def print_banner(txt:str='',space_before=False,space_after=False):
    banner = '#################################################################################'
    if space_before: print()
    print(banner)
    if len(txt):
        print(txt)
        print(banner)
    if space_after: print()


def rankVector(vec,ascending=True):
    """
    Return the position of each element in the vector after ranking
    1 argsort gives us the order of the indexes
    2 argsort^2 gives us the position of each index in the ordered list
    -> the ranking position
    :param ascending: 0 to lowest (True) or highest (False) value
    """
    return ([-1,1][ascending]*vec).argsort().argsort()

def peakVector(vec,lowest=True):
    """
    Returns a vector highlighting the position of either the 
        - maximum (lowest=False)
        - minimum (lowest=True)
    """
    return (([1,-1][lowest]*vec).argsort().argsort()==0).astype(int)

def statsVector(vals,higher=True,alpha=0.05,count=True,wilcox=False):
    """
    Returns a vector highlighting the position of either the 
        - Alternative lower than comparison (higher=False)
        - Alternative higher than comparison (higher=True)
    """
    stats_counts = np.zeros((vals.shape[0],))
    for ii in range(vals.shape[0]):
        p_vals = []
        for jj in range(vals.shape[0]):
            if ii == jj: continue
            if wilcox:
                p = stats.wilcoxon(vals[ii,:],vals[jj,:],alternative=['less','greater'][higher],zero_method="wilcox")[1]
            else:
                p = stats.ttest_rel(vals[ii,:], vals[jj,:], alternative=['less','greater'][higher])[1]
            p_vals.append(1 if np.isnan(p) else p)
        p_vals = np.array(p_vals)
        if wilcox:
            p_vals = multipletests(p_vals, alpha=alpha, method="holm")[1]
        if count: stats_counts[ii] += np.sum(p_vals<alpha)
        else: stats_counts[ii] = 1 if np.sum(p_vals<alpha) == vals.shape[0]-1 else 0
    return stats_counts