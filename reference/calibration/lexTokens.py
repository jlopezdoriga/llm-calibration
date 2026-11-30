from transformers import AutoTokenizer
import os
import torch
import matplotlib.pyplot as plt
from functions.miscellaneousFunctions import str2lst
import numpy as np

class lexicalCategories():
    def __init__(self):
        self.lexAll = ['ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ','NOUN',
                       'NUM', 'PART', 'PRON', 'PROPN', 'PUNCT', 'SCONJ', 'SYM', 'VERB','X']
        self.lex5 = ['NOUN','ADJ','VERB','PROPN','ADV','PUNCT']
        self.lex9 = ['ADJ','ADV','NOUN','VERB','ADP','DET','PRON','PUNCT']
        self.lex2num_map = {
                            'ADJ':0,
                            'ADP':1,
                            'ADV':2,
                            'AUX':3,
                            'CCONJ':4,
                            'DET':5,
                            'INTJ':6,
                            'NOUN':7,
                            'NUM':8,
                            'PART':9,
                            'PRON':10,
                            'PROPN':11,
                            'PUNCT':12,
                            'SCONJ':13,
                            'SYM':14,
                            'VERB':15,
                            'X':16,
                            }
        self.num2lex_map = {
                            0:'ADJ',
                            1:'ADP',
                            2:'ADV',
                            3:'AUX',
                            4:'CCONJ',
                            5:'DET',
                            6:'INTJ',
                            7:'NOUN',
                            8:'NUM',
                            9:'PART',
                            10:'PRON',
                            11:'PROPN',
                            12:'PUNCT',
                            13:'SCONJ',
                            14:'SYM',
                            15:'VERB',
                            16:'X',
                            }
        # This dictionary can be used to color simultaneously by passing self.color_dictionary.values()
        self.color_dictionary = {ii:self.colormap(ii) for ii in self.lexAll}
    def colormap(self,cat):
        colors = plt.cm.get_cmap('rainbow', len(self.lexAll))
        color_map = {category: i for i, category in enumerate(self.lexAll)}
        return colors(color_map[cat]) if isinstance(cat,str) else colors(color_map[self.num2lex(cat)])
    def colormap9(self,cat):
        colors = plt.cm.get_cmap('rainbow', len(self.lex9))
        color_map = {category: i for i, category in enumerate(self.lex9)}
        return colors(color_map[cat]) if isinstance(cat,str) else colors(color_map[self.num2lex(cat)])
    def num2lex(self,lst):
        return self.num2lex_map[lst] if isinstance(lst,np.int64) or isinstance(lst,int) else list(map(lambda x: self.num2lex_map[x],lst))
    def lex2num(self,lst):
        return self.lex2num_map[lst] if isinstance(lst,str) else list(map(lambda x: self.lex2num_map[x],lst))