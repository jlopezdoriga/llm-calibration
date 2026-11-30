we conducted a small experiment to evaluate question-answering confidence on the TriviaQA dataset using the methodology proposed by Lamb et al. "Improving Semantic Uncertainty Quantification in Language Model Question-Answering via Token-Level Temperature Scaling" (AISTATS 2026) for the TriviaQA datasey. In this setting, 10 short form trivia answers are generated given a context prompt, grouped into equivalent clusters with an auxiliary Natural Language Inference model, and then compared with the ground-truth answer. The confidence of each cluster is a function of the tokens of each answer of the cluster as described in the paper, of those we will use empirical semantic confidence (E-SC), likelihood semantic confidence (L-SC), mean likelihood semantic confidence (ML-SC), and bayesian semantic confidence (B-SC). Additionally, we will consider normalized likelihood semantic confidence (L-SC-norm) and the the probability of the sequence of tokens (SEQ-SC). We compared VIPER with temperature scaling in terms of calibration (ECE) and discrimination (AUROC) of the generated answers that is, evaluating response cluster confidence against answer correctness, not the next-token prediction metrics. We compared three training objectives: brier loss on the answer (Semantic Brier), negative log-likelihood of the answer (Semantic NLL), and the answer text token log-likelihoods (Token NLL), which is agnostic to whether the answer was correct. We implemented this experiment with Qwen2.5-7B-Instruct on 2,000 TriviaQA validation questions, each method on its own answers. ECE with 15 equal-mass bins. VIPER: mean ± sd over 3 head seeds.

**ECE ↓**

| Method | Training loss | Acc. | ESC | LSC | MLSC | BSC | LSC-norm | Sequence† |
|---|---|---|---|---|---|---|---|---|
| Base | — | .451 | .200 | .312 | .156 | .218 | .262 | .134 |
| Global T = 1.26 | Semantic Brier | .451 | .116 | .269 | .121 | .161 | .213 | .050 |
| Global T = 1.32 | Semantic NLL | .451 | .101 | .259 | .120 | .154 | .208 | .047 |
| Global T = 1.37 | Token NLL | .451 | **.093** | **.238** | .112 | .150 | .193 | .049 |
| VIPER | Semantic Brier | .443 | .122 | .257 | **.062** | .106 | **.182** | .046 |
| VIPER | Semantic NLL | .441 | .116 | .259 | .070 | **.090** | **.182** | **.028** |
| VIPER | Token NLL | .449 | .116 | .241 | .070 | .128 | .186 | .045 |

**AUROC ↑**

| Method | Training loss | ESC | LSC | MLSC | BSC | LSC-norm | Sequence† |
|---|---|---|---|---|---|---|---|
| Base | — | .838 | .837 | .840 | .834 | .841 | .865 |
| Global T = 1.26 | Semantic Brier | .850 | **.847** | .854 | .847 | .855 | .872 |
| Global T = 1.32 | Semantic NLL | .850 | .846 | .855 | .848 | .857 | .872 |
| Global T = 1.37 | Token NLL | .850 | .844 | .852 | .847 | .855 | .872 |
| VIPER | Semantic Brier | **.867** | **.847** | **.867** | **.860** | **.867** | **.891** |
| VIPER | Semantic NLL | .859 | .836 | .860 | .849 | .858 | .886 |
| VIPER | Token NLL | .854 | .841 | .854 | .839 | .854 | .862 |

We found that VIPER trained on Semantic Brier achieved the best AUROC for all of the semantic confidence functions, whereas for calibration it did for only 2 of the metrics, with VIPER with Semantic NLL achieving the best for 3 and T-scaling for 2. Although the semantic calibration is not much better for VIPER than or temperature-scaling, it proves an exciting starting point for further evaluation fo semantic calibration using VIPER.