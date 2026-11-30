import torch
import zipfile
import pandas as pd
import numpy as np
import os
from itertools import chain
import logging
from datasets import Dataset, load_dataset, DatasetDict
from torch.utils.data import DataLoader
from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling
from transformers.utils import logging as transformers_logging
transformers_logging.set_verbosity_error()
from models_classes.conditionalMaskCollator import DataCollatorForConditionalLexicalMasking
from models_classes.llmMeta import LLMinfo, DBinfo
from functions.miscellaneousFunctions import promptABCD,seed_worker
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class LLMloader():
    def __init__(self,model_id,use_conditional_mask=False,clf=False,device=None,n_cores=16):
        self.model_id = model_id
        self.dbs = DBinfo().checkpoints
        self.aux_tokenizer = None
        self.aux_collator = None
        self.aux_model = None
        self.mlm = LLMinfo().prediction_method[model_id] == 'mlm'
        self.clf = clf
        self.cond_masking = use_conditional_mask
        self.multiprocessing_cores = n_cores

        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = device

    #%% MODEL FUNCTIONS
    def model(self,device=None):
        device = self.device if device is None else device
        if self.mlm:
            self.aux_model = AutoModelForMaskedLM.from_pretrained(LLMinfo().model_checkpoints[self.model_id],
                                                                  torch_dtype=torch.bfloat16,device_map=device)
        else:
            self.aux_tokenizer = self.tokenizer() if self.aux_tokenizer is None else self.aux_tokenizer
            self.aux_model = AutoModelForCausalLM.from_pretrained(LLMinfo().model_checkpoints[self.model_id],
                                                                  torch_dtype=torch.bfloat16,device_map=device)
            self.aux_model.config.pad_token_id = self.aux_tokenizer.pad_token_id
        if hasattr(self.aux_model, "model") and hasattr(self.aux_model.model, "gradient_checkpointing_enable"):
            self.aux_model.model.gradient_checkpointing_enable()
        else:
            self.aux_model.gradient_checkpointing_enable()
        for param in self.aux_model.parameters():
            param.requires_grad = False
        return self.aux_model

    def tokenizer(self):
        self.aux_tokenizer = AutoTokenizer.from_pretrained(LLMinfo().model_checkpoints[self.model_id],extra_special_tokens={})
        if not self.mlm:
            self.aux_tokenizer.pad_token = self.aux_tokenizer.eos_token
        return self.aux_tokenizer
    
    def collator(self,tokenizer=None,masking_probability=0.15):
        tokenizer = self.tokenizer() if tokenizer is None else tokenizer
        if self.mlm:
            if self.cond_masking:
                # ignTKN = IgnoreTokens().list_tokens(LLMinfo().model_checkpoints[self.model_id])
                self.aux_collator = DataCollatorForConditionalLexicalMasking(tokenizer=tokenizer,
                                                                             mlm_probability=masking_probability,
                                                                             random_replace_prob=0.,
                                                                             ignore_lexical_tokens=ignTKN)
            else:
                self.aux_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, 
                                                                    mlm_probability=masking_probability,
                                                                    random_replace_prob=0.)
        else:
            self.aux_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        return self.aux_collator

    def model_tokenizer_collator(self,masking_probability=0.15):
        tok = self.tokenizer()
        return self.model(self.device),tok,self.collator(masking_probability=masking_probability)

    #%% DATABASE AND DATALOADER FUNCTIONS
    def database(self,dataset_id,group=None,tuning=False):
        # Remove cache warnings
        logging.getLogger("datasets").setLevel(logging.ERROR)
        if dataset_id == 'amz_short':
            dataset = load_dataset(self.dbs[dataset_id.replace('_short','')], split="train[:32]").rename_column('content', 'text').remove_columns(['title','label'])
        if dataset_id == 'amz': #test -> 400k rows
            # partition = "test[50%:]" if tuning else "test[:50%]"
            partition = "train[5%:10%]" if tuning else "train[:5%]"
            try:
                dataset = load_dataset(self.dbs[dataset_id],split=partition).rename_column('content', 'text').remove_columns(['title','label'])
            except:
                dataset = load_dataset("fancyzhx/amazon_polarity",split=partition).rename_column('content', 'text').remove_columns(['title','label'])
        elif dataset_id == 'imdb': #unsupervised -> 50k rows
            partition = "unsupervised[50%:]" if tuning else "unsupervised[:50%]"
            try:
                dataset = load_dataset(self.dbs[dataset_id],split=partition).remove_columns(['label'])
            except:
                dataset = load_dataset('stanfordnlp/imdb',split=partition).remove_columns(['label'])
        elif dataset_id == 'civil':
            dataset = load_dataset(self.dbs[dataset_id], split="train[:1%]")
        elif dataset_id == 'mmlu':
            dataset = load_dataset(self.dbs[dataset_id],'all',split='test')
            dataset = dataset.add_column('text',promptABCD(dataset)).remove_columns(['question','subject','choices'])
        elif dataset_id == 'trivia': # train -> 60k rows
            partition = "train[50%:]" if tuning else "train[:50%]"
            dataset = load_dataset(self.dbs[dataset_id], split=partition).rename_column('context','text').remove_columns(['question', 'answers', 'key', 'labels'])
            dataset = dataset.map(lambda x: {"text": x["text"][:8000]}, num_proc=self.multiprocessing_cores)
        return DatasetDict({'unsupervised': dataset})

    def formatQA(self,sample):
        input = 'Question: ' + sample['question'] + ' Choices: '
        for ii,lttr in enumerate(['A','B','C','D']):
            input += ' %s: %s'%(lttr,sample['choices'][ii])
        input += ' Answer:'
        return input
    
    def tokenize_function(self,examples):
        max_len = min(self.aux_tokenizer.model_max_length,512)
        if not (isinstance(examples['text'],list) and isinstance(examples['text'][0],str)):
            raise Exception('Tokenize function encounters strings instead of lists')
        result = self.aux_tokenizer(examples["text"], truncation=True,
                                    # padding='max_length',
                                    padding=False, # try to see if removing the padding before the grouping helps the performance or something
                                    max_length=max_len)
        return result

    def group_texts(self,examples):
        chunk_size = 256
        # columns_to_process = ['input_ids', 'attention_mask']
        columns_to_process = examples.keys()
        # Concatenate all texts
        concatenated_examples = {kk: list(chain.from_iterable(examples[kk])) for kk in columns_to_process} # pos
        # Compute length of concatenated texts
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the last chunk if it's smaller than chunk_size
        total_length = (total_length // chunk_size) * chunk_size
        # Split by chunks of max_len
        result = {k: [t[i : i + chunk_size] for i in range(0, total_length, chunk_size)] for k, t in concatenated_examples.items()}
        # Create a new labels column
        result["labels"] = [ii.copy() for ii in result["input_ids"]]
        return result
    
    def dataloader(self,dataset_id,batch_size=64,loaded_ds=None,group=None,validation=False,tvt=False,tuning=False,seed=42):
        # Set seed
        g = torch.Generator()
        g.manual_seed(seed)

        # Generate and customize tokenizer in case it has not been done yet
        self.aux_tokenizer = self.tokenizer() if self.aux_tokenizer is None else self.aux_tokenizer
        # Allow to manually introduce the specified database
        if loaded_ds is None: 
            ds = self.database(dataset_id,group=group,tuning=tuning)
        else:
            ds = loaded_ds
        # Tokenize and remove unnecessary columns
        tokenized_datasets = ds.map(self.tokenize_function, batched=True,num_proc=self.multiprocessing_cores,remove_columns=['text'],keep_in_memory=False)
        rmv_cls = []
        if self.model_id == 'bert':
            rmv_cls = ["token_type_ids"]#,"word_ids"]
        tokenized_datasets = DatasetDict({kk: tokenized_datasets[kk].remove_columns(rmv_cls) for kk in list(tokenized_datasets.keys())})
        # Group text for the token inputation case where the separation lacks meaning, preserving independent samples otherwise
        lm_datasets = tokenized_datasets.map(self.group_texts, batched=True,num_proc=self.multiprocessing_cores,keep_in_memory=False)
        # Tiny evaluation DDBB like MMLU have a single big batch - if dataset_id == 'mmlu': batch_size = len(ds['unsupervised'])
        # Split in two cases for train-validation schedulers, or 3 for train, val, test
        self.aux_collator = self.collator() if self.aux_collator is None else self.aux_collator

        # Common DataLoader kwargs for worker seed control
        num_workers = 4 if self.multiprocessing_cores is not None else 0
        dl_kwargs = {"batch_size": batch_size,
                     "collate_fn": self.aux_collator,
                     "num_workers": num_workers,
                     "pin_memory": False if self.multiprocessing_cores is not None else False,
                     "worker_init_fn": seed_worker if num_workers > 0 else None,
                     "generator": g}

        if validation:
            split_db = lm_datasets['unsupervised'].train_test_split(0.5,seed=seed)
            return (DataLoader(split_db["train"],shuffle=True,**dl_kwargs),
                    DataLoader(split_db["test"],shuffle=False,**dl_kwargs))
        elif tvt:
            split_db = lm_datasets['unsupervised'].train_test_split(1./3.,seed=seed)
            split_db2 = split_db['train'].train_test_split(0.5,seed=seed)
            return (DataLoader(split_db2["train"],shuffle=True,**dl_kwargs),
                    DataLoader(split_db2["test"],shuffle=False,**dl_kwargs),
                    DataLoader(split_db["test"],shuffle=False,**dl_kwargs))
        else:
            return DataLoader(lm_datasets["unsupervised"],shuffle=True,**dl_kwargs)

    def tiny_dataloader(self,batch_size=64,validation=False):
        self.aux_tokenizer = self.tokenizer() if self.aux_tokenizer is None else self.aux_tokenizer
        ds = self.database('amz_short')
        tokenized_datasets = ds.map(self.tokenize_function, batched=True,remove_columns=['text'],keep_in_memory=False)
        rmv_cls = []#"word_ids"]
        if self.model_id == 'bert':
            rmv_cls += ["token_type_ids"]
        tokenized_datasets = DatasetDict({kk: tokenized_datasets[kk].remove_columns(rmv_cls) for kk in list(tokenized_datasets.keys())})
        lm_datasets = tokenized_datasets.map(self.group_texts, batched=True,keep_in_memory=False)
        self.aux_collator = self.collator() if self.aux_collator is None else self.aux_collator
        if validation:
            split_db = lm_datasets['unsupervised'].train_test_split(0.5)
            return DataLoader(split_db["train"],batch_size=batch_size,collate_fn=self.aux_collator),\
                   DataLoader(split_db["test"],batch_size=batch_size,collate_fn=self.aux_collator)
        else:
            return DataLoader(lm_datasets["unsupervised"],batch_size=batch_size,collate_fn=self.aux_collator)