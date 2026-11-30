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

Qwen2.5-7B-Instruct, 2,000 TriviaQA validation questions, each method on its own answers. ECE with 15 equal-mass bins. VIPER: mean over 3 head seeds. Bold: best in column.
LSC-norm: LSC with length-normalised log-probabilities. †Sequence: probability of the greedy answer's tokens (stop token included) under the head that generated it; not a cluster measure, and seed 0 only for VIPER.
