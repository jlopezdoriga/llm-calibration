Report

1. [Results at a glance](#summary)
2. [1. Why the old training stalled](#why)
3. [2. What changed](#changes)
4. [3. The intuition](#intuition)
5. [4. Pipeline and data](#pipeline)
6. [5. Experimental setup](#setup)
7. [6. Results](#results)
8. [7. Conclusions](#conclusions)

Appendix

1. [A. Previous results audit](#a-audit)
2. [B. Runs and provenance](#a-runs)
3. [C. Fits and learning rates](#a-fits)
4. [D. Full paired differences](#a-paired)
5. [E. Measures and metrics](#a-defs)
6. [F. MMLU (preliminary)](#a-mmlu)
7. [G. Code and tests](#a-code)
8. [H. Open issues](#a-issues)

VIPER · Variational Implicit Perturbation · answer-level training

# Same VIPER, new objective: answer-level calibration error falls by up to two thirds

Trained the paper's way, on text passages with next-token NLL, VIPER leaves the calibration of the model's answers where it was. Trained instead on **whether the model's own answer is correct**, the same module lowers answer-level ECE by 19–66% across six confidence measures on TriviaQA. It also ranks right and wrong answers better, and accuracy is unchanged.

Change in calibration error (ECE) relative to the base model VIPER, paper training (passages) VIPER, answer training global temperature, fitted

**−61%**ML-SC calibration error (0.156 → 0.061); a fitted temperature gets −22%

**+0.026**AUROC of the answer's probability (0.865 → 0.891): better at telling right from wrong

**−0.3 pt**accuracy (0.451 → 0.448), interval includes 0

**≤ 3%**change in any ECE with the paper's passage training

Exploratory Qwen2.5-7B-Instruct, 2,000 TriviaQA validation questions, each model generating its own answers and 10 samples, one seed. Runs 16–19 Oct 2026 on the C3 cluster.

## In short

- **What changed is the training, not the module.** VIPER keeps its place between the transformer and the frozen prediction head. Before, it learned from passages with token NLL and never saw a question or an answer. Now it learns from questions, the answers the model actually gives, and whether those answers are right. The loss is Brier, applied only to the answer tokens.
- **The noise now does something.** Under the old objective σ(ct) stayed at 1 and VIPER acted as a weak global temperature. Under the new one, σ varies with the input, adding noise where the model tends to be wrong. That is why discrimination (AUROC) improves, which no temperature can do.
- **It reaches the measures it was not trained on.** Training uses only the greedy answer's probability, yet ECE also drops on the sample-based semantic measures (ML-SC −61%, B-SC −49%, E-SC −37%).
- **Where it stands.** VIPER has lower ECE than a properly fitted global temperature on 5 of 6 measures (significantly on 3), and better Brier and AUROC on the answer's probability. A deterministic per-token temperature predicted from the same embedding, T(x), is at least as strong on the answers we could compare. Running it as a generation head is the next test.

## 1Why the old training stalled

VIPER (Variational Implicit Perturbation) is the module from our paper. It sits between the frozen transformer and the frozen prediction head. From each contextual embedding *x* (ct in the paper) a conditional network gives a mean μ(x) and a scale σ(x). VIPER draws a latent *z*, maps it through a generator to an additive perturbation, and passes *x + dec(z)* to the head. The output distribution is the average over several draws. In principle σ(x) gives an input-dependent amount of noise, so the model could be less confident exactly where it tends to be wrong.

In practice the earlier recipe never asked σ(x) to do that:

1. **Wrong data.** It trained on evidence passages (TriviaQA) or reviews (Amazon), cut into 256-token blocks. It never saw a question or an answer in the chat format used at evaluation.
2. **Answer tokens are drowned out.** The loss averages next-token NLL over every token. Most tokens are easy continuations, so the few tokens that decide an answer carry almost no weight.
3. **The objective is already nearly satisfied.** On passages the base model is close to calibrated: a single temperature of 1.11 fixes it. Once VIPER gets there, NLL has nothing left to ask of σ(x).
4. **Nothing says when the model is wrong.** The KL term pulls σ towards 1, and no part of the loss rewards more noise on errors. Measured: σ = 1.000 with a properly working trainer, and the decoder perturbs the hidden state by 0.25–3%.

The result, across the latent-size, depth and trainer ablations, is a uniform softening of the output, which is what a temperature does. Against a correctly fitted temperature, VIPER's ECE gain disappears. When we ran three of these VIPER models through the semantic pipeline (open-ended TriviaQA answers, 10 samples per question), every difference from the base model had a confidence interval containing 0, on every measure (|ΔECE| ≤ 0.005).

The real gap is at the answer level. Tokens on passages need T ≈ 1.1, while the model's answers are strongly overconfident: the greedy answer's probability averages 0.58 for 45% accuracy. A head trained on tokens cannot see that gap.

## 2What changed

The architecture stays almost the same. What changes is what the head is trained on, which tokens count, and what the loss rewards.

#### Before: passage training

Passages in 256-token blocksno question, no chat template

↓

LLM forward pass every stepevery token is a target

↓

Stage 1: reconstruction (4,000 steps)MSE(x, x̂) + β·KL

↓

Stage 2: calibration (2,000 steps)next-token NLL of the MC-averaged head + β·KL

↓

Checkpoint with the best ECE on one validation batch

#### Now: answer training

Training questions, rendered exactly as at evaluationTriviaQA train split, chat template

↓

Base model answers greedily, answer graded oncey = 1 if correct, 0 if not

↓

Cache: hidden states at the answer tokens onlyone LLM pass per question, stored to disk

↓

Train the head on the cache (no LLM)Brier(P(answer), y); KL off

↓

Checkpoint with the best Brier on a 10% held-out split

|  | Previous training | Answer-level training |
| --- | --- | --- |
| **Data** | Text passages (TriviaQA evidence, Amazon reviews), 256-token blocks | Questions from the benchmark's training split, in the evaluation's chat template, with the model's own answers |
| **Tokens with loss** | All of them | Only the answer tokens. Prompt tokens are never stored, so they cannot enter the loss |
| **Target** | The next token of the text | Whether the model's own greedy answer is correct (0/1). Gold answers only grade; they are never target tokens |
| **Loss** | (1−β)·NLL + β·KL to N(0, I), after an MSE reconstruction stage | Brier: (P(answer) − y)², where P(answer) is the head's probability of the whole answer. No reconstruction stage, KL off |
| **What is learned** | μ(x) and σ(x): a shift of the predictor plus noise | σ(x) and the decoder, with μ ≡ 0: the head can only add zero-mean noise, so it softens rather than moves the answer |
| **Starting point** | Random encoder and decoder | Last encoder and decoder layers start at zero, so training starts exactly at the base model (σ = 1, no perturbation) |
| **LLM cost during training** | A forward pass of the 7B model on every step | None. Hidden states are cached once (≈ 25 min on one A40); each fit takes minutes |
| **Model selection** | Lowest ECE on a single validation batch | Lowest Brier on the whole held-out selection split, step 0 included |
| **Baselines** | Global T fitted with a capped optimiser; ATS, Platt, vector scaling at token level | Global T (unconstrained grid), Platt, T(x) and a linear probe, all trained on the same cache, splits and loss |
| **Evaluation** | Token-level ECE on held-out passages | Answer-level ECE, Brier and AUROC on 2,000 held-out questions, with question-bootstrap confidence intervals |

VIPER's block layout is unchanged (it loads into the same evaluation head), so a checkpoint trained this way drops into the semantic and debate pipelines without code changes.

## 3The intuition

### Confidence should track correctness

A calibrated model is right 70% of the time when it says 70%. To learn that, the head needs examples of the situation it will face: a question, the answer the model actually gives, and whether that answer was right. The Brier loss then says exactly one thing. When the model is wrong, lower the probability of its answer; when it is right, raise it. Brier is a proper scoring rule, so its optimum is the calibrated probability.

### Why the model's own answers and not the gold answers

Training NLL on gold answers would teach the head *which* answer to give. That changes accuracy and turns calibration into in-domain adaptation, the confound we found in the old results. Training on the model's own answers only teaches *how much to trust* the answer it already gives.

### Why the noise can now matter

Averaging the head over noisy draws flattens the output distribution: more noise means lower confidence. With μ ≡ 0, the only lever VIPER has is how much noise to add at each input. The Brier gradient pushes σ(x) up where the model tends to be wrong and down where it tends to be right. That makes VIPER an **input-dependent, stochastic temperature**. After training, σ(x) has mean 1.26 and a spread of 0.41 across answers. Under the old recipe it was 1.000 with no spread.

### Why caching is exact

The head sits after the last transformer layer. Changing it never changes the hidden states of later positions, which depend only on the tokens. So with the answer tokens fixed, one pass of the LLM gives every input the head will ever see during training, and the head trains on stored tensors in minutes.

### Why the baselines must also be input-dependent

A global temperature can only fix average overconfidence. It cannot tell an easy question from a hard one. Any head that reads the hidden state can, so the fair test of VIPER's noise is against a deterministic head with the same input: a temperature predicted from the hidden state, T(x), and a probe that predicts P(correct | x) directly. If those match VIPER, the noise itself adds nothing for calibration.

## 4Pipeline and data

```
madcal harvest configs/harvest_qwen7b_trivia.yaml               GPU, once (≈ 25 min)
madcal fit configs/fit_<arm>.yaml --cache <cache> --seed N     one head per run (minutes)
madcal compare <cache> <fit> …                                 every head on the evaluation questions
madcal run configs/semantic_vae_answer_qwen7b_trivia.yaml       VIPER generating its own answers
```

### Harvest: the training database

- Each question is rendered exactly as in the semantic runs (same chat template and instruction: *"Respond with only the exact answer, as a single short phrase on a single line."*). The base model answers greedily, with at most 16 tokens.
- The answer is extracted, normalised as in the official TriviaQA script, and graded against the gold aliases.
- One teacher-forced pass over prompt + answer captures the input of `lm_head` at each answer token, including the stop token, through a forward hook. These are 3,584-dimensional vectors, stored as float16.
- Stored per question: id, split role (train or evaluation), correctness, the answer token ids, and the hidden states at those positions. The prompt's hidden states are never stored.
- The cache records full provenance: model revision, code commit, dtype and counts. It also stores the `lm_head` weights with their hash, and it can't be read until the harvest completes.

### The heads compared

| Head | What it learns | Reads the hidden state? | Can change the answer? |
| --- | --- | --- | --- |
| base | nothing (T = 1) | no | no |
| global T | one temperature, by grid search over T ∈ \[0.25, 32\] | no | no |
| Platt | a, b on the logit of the base confidence | no | no (reports a number) |
| T(x) | a temperature per token, softplus(w·x + b) + 0.05, starting at T = 1 | yes | no (dividing logits never changes the top token) |
| probe | P(correct \| x) from the last answer token | yes | no (reports a number) |
| VIPER | σ(x) and the decoder, μ ≡ 0, 5 noise draws averaged in probability space | yes | yes: noise can change the top token |

Every head maps an answer to a confidence: the product of its probabilities for the answer's tokens (the probe outputs it directly). Every head is trained with the same Brier loss, data, splits and checkpoint rule.

## 5Experimental setup

Model

Qwen2.5-7B-Instruct, float16, frozen. Hidden size 3,584. NVIDIA A40 GPUs on the UC3M C3 cluster.

Training data

20,000 questions sampled from TriviaQA `rc.nocontext` *train* (76,523 unique). 19 were dropped because their text matches an evaluation question. Training accuracy is 0.469.

Selection split

10% of the training questions (1,939), chosen by a seeded hash of the id. Used only to pick the learning rate and the checkpoint.

Evaluation

The same 2,000 TriviaQA *validation* questions used in the earlier semantic runs. Never seen in training or selection. Base accuracy 0.451.

VIPER

Latent 1,024, one layer each way, 5 noise draws. AdamW, lr 1e-5, batches of 64 questions, 2,000 steps, evaluated every 100 steps. Best step 1,900.

Metrics

ECE (15 equal-mass bins), Brier, AUROC (does confidence rank right answers above wrong ones?). 95% intervals come from 2,000 bootstrap resamples of questions. Differences are paired by question.

Two evaluations

**(a)** Every head scores the base model's answers from the cache. This is exact for heads that cannot change the answer. **(b)** VIPER generates its own greedy answer and 10 samples (at T = 1) through the semantic pipeline, alongside the base model and global T run the same way. This is the real behaviour of VIPER.

## 6Results

### 6.1 All heads, scoring the base model's answers

| Head | Mean conf. | ECE ↓ | Brier ↓ | AUROC ↑ |
| --- | --- | --- | --- | --- |
| base | 0.584 | 0.132 | 0.173 | 0.863 |
| global T (T = 1.26) | 0.476 | 0.047 | 0.149 | 0.870 |
| Platt | 0.497 | 0.047 | 0.153 | 0.863 |
| T(x) | 0.455 | 0.021 | 0.123 | 0.905 |
| probe | 0.497 | 0.057 | 0.129 | 0.905 |
| VIPER | 0.482 | 0.037 | 0.139 | 0.884 |

Exploratory TriviaQA, 2,000 evaluation questions, accuracy 0.452 for every row (all score the same answers), seed 0. Learning rates for T(x), probe and VIPER were picked on the selection split. Mean confidence for the probe is its predicted P(correct).

- Every trained head removes most of the overconfidence: ECE falls from 0.132 to 0.02–0.06.
- Only heads that read the hidden state improve AUROC. Global T and Platt barely change the ranking (+0.006 and 0), while T(x) and the probe add +0.04 and VIPER +0.02.
- VIPER − global T: Brier −0.009 \[−0.015, −0.004\], AUROC +0.014 \[+0.005, +0.023\], ECE −0.010 \[−0.029, +0.006\] (not significant).
- T(x) − global T: Brier −0.025 \[−0.032, −0.019\], AUROC +0.035 \[+0.026, +0.044\], ECE −0.026 \[−0.040, −0.004\]. On these answers T(x) is the best head.

### 6.2 VIPER generating its own answers

Table 6.1 scores the base model's answers. Most heads cannot change those answers, but VIPER can. So we ran it as the model's output head through the semantic pipeline: it produces its own greedy answer and 10 samples, and we compare it with the base model and with global T run the same way. We also include VIPER trained with the paper's recipe on TriviaQA passages, run on the same questions.

**0.448 vs 0.451**accuracy, VIPER vs base: −0.003 \[−0.009, +0.004\]

**285 / 2,000**answers whose wording changes

**23 vs 18**right → wrong vs wrong → right

base VIPER, paper training global T (1.26) VIPER, answer-trained

Exploratory ECE (15 equal-mass bins) on each head's own answers, lower is better. "Sequence" is the greedy answer's own probability, the quantity the head was trained on. The others are the sample-based semantic measures (appendix E). The passage-trained VIPER follows the paper's recipe and trainer on TriviaQA passages (seed 42). That run did not record the sequence probability.

| Measure | base | VIPER, paper training | global T | VIPER, answers | VIPER − global T |
| --- | --- | --- | --- | --- | --- |
| ECE ↓ |  |  |  |  |  |
| sequence (trained) | 0.134 | — | 0.050 | 0.046 | −0.004 \[−0.024, +0.013\] |
| E-SC | 0.200 | 0.197 | 0.116 | 0.127 | +0.011 \[−0.005, +0.022\] |
| L-SC | 0.312 | 0.309 | 0.269 | 0.253 | −0.016 \[−0.028, +0.002\] |
| L-SC-norm | 0.262 | 0.260 | 0.213 | 0.183 | −0.030 \[−0.040, −0.015\] |
| ML-SC | 0.156 | 0.155 | 0.121 | 0.061 | −0.061 \[−0.068, −0.030\] |
| B-SC | 0.218 | 0.213 | 0.161 | 0.111 | −0.050 \[−0.065, −0.037\] |
| Brier ↓ |  |  |  |  |  |
| sequence (trained) | 0.172 | — | 0.148 | 0.136 | −0.012 \[−0.019, −0.006\] |
| E-SC | 0.210 | 0.209 | 0.173 | 0.168 | −0.006 \[−0.014, +0.002\] |
| ML-SC | 0.187 | 0.186 | 0.170 | 0.155 | −0.016 \[−0.025, −0.007\] |
| AUROC ↑ |  |  |  |  |  |
| sequence (trained) | 0.865 | — | 0.872 | 0.891 | +0.019 \[+0.010, +0.029\] |
| E-SC | 0.838 | 0.839 | 0.850 | 0.865 | +0.015 \[+0.003, +0.027\] |
| ML-SC | 0.840 | 0.841 | 0.854 | 0.864 | +0.010 \[−0.003, +0.023\] |
| Accuracy |  |  |  |  |  |
| greedy answer | 0.451 | 0.454 | 0.451 | 0.448 | −0.003 \[−0.009, +0.004\] |

Exploratory TriviaQA, 2,000 validation questions, each head on its own answers, one seed. Brackets are 95% paired question-bootstrap intervals; green marks intervals that exclude 0 in VIPER's favour. Every answer-trained VIPER − base calibration difference excludes 0 except L-SC AUROC. Every passage-trained VIPER − base difference includes 0. Full tables in appendix D.

**Two checks passed.** Re-running the base model gives results identical to the 15 October run (every difference exactly 0). Base and global T reproduce the cached-answer numbers of table 6.1 (Brier 0.172 vs 0.173). Global T's accuracy matches base exactly, as it must.

### 6.3 Does the loss matter? Brier, log loss and token NLL

Answer training changed several things at once: QA data, loss only at answer tokens, and Brier instead of NLL. To isolate the loss, we refitted VIPER with everything else fixed (same cache, answer positions, steps and learning-rate grid; every loss picked lr 1e-5) and ran each fit as a generation head, as in 6.2. The tick in each chart is a global temperature fitted with the same loss.

Brier

(c − y)², with c = p(greedy answer) under the head and y = 1 if that answer is correct.

Log loss

−\[y log c + (1 − y) log(1 − c)\]. Another proper scoring rule of confidence against correctness.

Token NLL

−(1/|a\*|) Σt log p(a\*t | x, a\*\<t), with a\* the greedy answer when it is correct and the gold answer when it is wrong. This is the paper's objective, applied to QA data at the answer tokens.

VIPER trained with Brier loss: change in ECE relative to the base model VIPER, paper training (passages) VIPER, answer training with Brier loss global temperature, Brier-fitted (T = 1.26)

VIPER trained with log loss: change in ECE relative to the base model VIPER, paper training (passages) VIPER, answer training with log loss global temperature, log-loss-fitted (T = 1.32)

VIPER trained with gold token NLL: change in ECE relative to the base model VIPER, paper training (passages) VIPER, answer training with token NLL global temperature, NLL-fitted (T = 1.37)

Exploratory ECE (15 equal-mass bins) on each head's own answers, seed 0, 2,000 validation questions. Every VIPER − base ECE difference has a 95% paired question-bootstrap interval excluding 0. The Brier chart is the one at the top of the report, on a wider axis.

| Own answers | base | VIPER, Brier | VIPER, log loss | VIPER, token NLL |
| --- | --- | --- | --- | --- |
| ECE, sequence ↓ | 0.134 | 0.046 | 0.028 | 0.045 |
| Brier, sequence ↓ | 0.172 | 0.136 | 0.137 | 0.153 |
| AUROC, sequence ↑ | 0.865 | 0.891 | 0.886 | 0.862 |
| AUROC, E-SC ↑ | 0.838 | 0.865 | 0.855 | 0.850 |
| AUROC, ML-SC ↑ | 0.840 | 0.864 | 0.855 | 0.853 |
| Accuracy | 0.451 | 0.448 | 0.441 | 0.448 |

Exploratory Seed 0. Global T on the sequence: AUROC 0.872 and Brier 0.148 at every fitted T. Red: token-NLL VIPER below global T; log-loss VIPER accuracy −1.0 pt \[−1.6, −0.4\] vs base.

- **On ECE the loss barely matters.** All three VIPERs cut every measure's ECE by similar amounts; no loss wins everywhere.
- **Discrimination is what separates them.** Trained with token NLL, VIPER ranks right and wrong answers no better than the base model and worse than a global temperature. Brier and log loss keep the AUROC gain. The cached-answer comparison with 3 seeds agrees: token NLL is worse than Brier on Brier score and AUROC on every seed, for VIPER and T(x), while log loss matches Brier.
- **So the ingredient that matters is training confidence against correctness**, not the QA data or answer positions alone. A comparison on ECE alone would hide this.

## 7Conclusions

1. **The objective was the problem, not the architecture.** The same VIPER block, trained on answer correctness instead of passage NLL, goes from "no measurable effect" to large calibration gains on every answer-level measure.
2. **The noise becomes input-dependent.** σ(x) now varies across answers (mean 1.26, spread 0.41). That is why VIPER improves AUROC, which no global temperature can do.
3. **It beats a properly fitted global temperature** on the quantity it was trained on (Brier, AUROC), and on three of five sampled semantic measures (ECE of ML-SC, B-SC and L-SC-norm), without a measurable change in accuracy. On E-SC it ties global T on ECE and wins on AUROC.
4. **It is not the best head yet.** On the base model's answers, a deterministic T(x) beats it on every metric, and the probe on Brier. Based on these runs, the stochastic form adds nothing a learned per-token temperature cannot do. What VIPER and T(x) share, and the probe lacks, is that they change the distribution the model samples from, so they can calibrate sample-based measures and multi-agent debate.
5. **The loss works through correctness.** Brier and log loss give the same result; the paper's token NLL on the same QA data cuts ECE as much but loses the AUROC gain (6.3).
6. **Everything is exploratory:** one model, one benchmark, one seed per head, learning rates picked on the selection split.

### Next steps

1. Run **T(x) as a generation head** through the same semantic pipeline. It is the baseline that matters for VIPER.
2. Fix the learning-rate rule: a shared grid {1e-6, 1e-5, 1e-4}, chosen per head inside the fit. Then rerun every head with 3 seeds and 4,000 steps; T(x) and VIPER were still improving at step 2,000.
3. Try VIPER + global T (the paper's combined arm), and more noise draws.
4. Move the best heads into the multi-agent debate experiments.

## Appendix

Detail for Lauren and Juan: the audit of the earlier results, run provenance, fit settings, full tables, definitions and open issues.

## AAudit of the previous results

These findings come from the syntactic `calibration/` repository and the semantic runs between 29 September and 15 October. They motivated the change of objective.

- **Capped global temperature.** `trainT_evaluate.py` fitted T with AdamW at lr 1e-4 for 1,000 steps on a cosine schedule. The learning-rate multipliers sum to about 500, so |Δ log T| ≤ 0.05 and T can only land in \[0.951, 1.051\]. Committed temperatures sit at the cap (Qwen 1.045). The converged optimum for Qwen/Amazon is 1.110.
- **With a fitted T VIPER's ECE advantage disappears.** Qwen/Amazon: base + fitted T reaches ECE 0.0073. 17 of 18 VIPER configurations + fitted T are worse (0.0068–0.0315), and the one exception is within seed noise. Juan's checkpoint at his capped T reproduces the paper (0.0203 vs 0.0236), but at a fitted T it gives 0.0098 against 0.0077.
- **The ">40%" figure is relative to no calibration** (`plotTscaleBars(relative=True)` divides by `none`), not relative to temperature scaling. "Lowest ECE in 20/24" counts the better of VIPER or VIPER+T per cell. VIPER+T alone is best in 16/24.
- **VIPER trainer never zeroed gradients** (`VALM.trainstep`). Each update summed every previous gradient. This is what made earlier VIPER models move (σ ended at 1.10) and what made them vary across seeds. With the fix at lr 1e-6, σ stays at 1.000 and VIPER equals T alone.
- **Checkpoint selection on one batch.** "Best validation ECE" was the best of 2,000 single-batch ECEs: an isolated easy batch (step 368: ECE 0.021 vs a mean of 0.058 ± 0.014).
- **ATS looks under-trained** by the same optimiser: it is worse than no calibration in several cells (Ministral/trivia 0.0571 vs 0.0030).
- **Semantic VIPER models had no answer-level effect.** The amz VIPER, the passage-trained TriviaQA VIPER (old trainer) and the passage-trained TriviaQA VIPER (fixed trainer, lr 1e-5) all have every difference from base within its CI (section 6.2).

## BRuns and provenance

Repository `llm-calibration`, branch `training/answer-heads`: 0428f2c (pipeline), 7769dfa (device fix), 2719284 (global-T grid fix), 153b6a7 (sequence signal and semantic configs). Model revision `a09a35458c70`.

| Job | What | Time | Output |
| --- | --- | --- | --- |
| 49768 | harvest TriviaQA (20,000 train + 2,000 evaluation) | 25 min | results/harvest/6fd6a4f1c5c620f9 |
| 49774 | fits, 5 heads × seeds 0–2, lr 1e-3 | 39 min | gradient heads diverged; see C |
| 49788 | lr sweep {1e-6, 1e-5, 1e-4}, T(x) / probe / VIPER, seed 0 | 34 min | results/fits/\<hash> |
| 49790 | compare, best seed-0 fit per head | 15 min | compare-6fd6a4f1c5c620f9.parquet |
| 52257 | semantic run, base | 25 min | config 75373cf57f7a2435 |
| 52258 | semantic run, global T 1.2619 | 34 min | config 9a3378e8fe47b12a |
| 52259 | semantic run, answer-trained VIPER (fit e7480ecea0d3f811) | 36 min | config 74ad377d0fa400b4 |
| login node | `madcal semantic` with base and with global T as reference | 2 × 95 min | results/analysis/semantic-20261019-ref-{base,glb}.\* |
| 54292–5 | semantic runs (34d0e8f fits, 8b237bd configs): VIPER log loss (fit 42971f62), VIPER token NLL (fit 8d7eac4e), global T 1.3195 and 1.3660 | 32–38 min | configs 83cd20b6, 334ef90a, b00ace3d, 61e72df2 |
| 54322 | `madcal semantic` with base as reference (section 6.3) | 157 min | results/analysis/semantic-20261028-ref-base.\* |

Earlier semantic arms in the same analysis: base 436cdc16 (15 Oct), amz VIPER latent 1024 β 1e-4 3046678b, TriviaQA passage VIPER old trainer seed 42 5e92a729, fixed trainer lr 1e-5 40ac4e72. Selected seed-0 fits: global T 1805b465, Platt 58a8c140, T(x) ecbf77b1, probe f9ea9ef0, VIPER e7480ece.

## CFits and learning rates

All gradient heads: AdamW, batches of 64 questions, 2,000 steps, selection Brier on all 1,939 selection questions every 100 steps, best step kept (step 0 included). At the originally configured lr 1e-3, T(x), the probe and VIPER diverged on the first step: hidden states have norm ≈ 3 over 3,584 dimensions, so one Adam step moves the logit by about 10. The best-step rule kept step 0, so those fits are just the starting model.

| Head | lr | Selection Brier | Best step | Diagnostics |
| --- | --- | --- | --- | --- |
| global T | grid | 0.1597 | — | T = 1.262 |
| Platt | 1e-3 | 0.1600 | 800 | scale 0.63, shift −0.50 |
| T(x) | 1e-6 | 0.1423 | 2,000 | T mean 1.23, sd 0.32 |
| T(x) | **1e-5** | **0.1278** | 2,000 | T mean 1.22, sd 0.40 |
| T(x) | 1e-4 | 0.1364 | 300 | T mean 1.41, sd 0.49 |
| probe | 1e-6 | 0.1962 | 2,000 |  |
| probe | 1e-5 | 0.1470 | 2,000 |  |
| probe | **1e-4** | **0.1274** | 1,900 |  |
| VIPER | 1e-6 | 0.1717 | 1,400 | σ 1.001, ‖dec(z)‖/‖x‖ ≈ 0 |
| VIPER | **1e-5** | **0.1474** | 1,900 | σ mean 1.257, sd 0.406, ‖dec(z)‖/‖x‖ 2.0%, μ ≡ 0 |
| VIPER | 1e-4 | 0.1478 | 1,900 | unstable: σ sd 163, ‖dec(z)‖/‖x‖ 2.4 |
| Base model selection Brier: 0.1717. Global T and Platt are deterministic, so their three seeds coincide. |  |  |  |  |

The learning rate was chosen by selection Brier after seeing these runs. That rule is not yet implemented inside `fit`, so the choice is not pre-registered. Evaluation numbers are unaffected, because the evaluation questions were never used.

## DFull paired differences (own answers)

| Measure | VIPER − base, ECE | Brier | AUROC | VIPER − global T, ECE | Brier | AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| sequence | −0.088 \[−0.098, −0.069\] | −0.036 \[−0.043, −0.029\] | +0.025 \[+0.016, +0.035\] | −0.004 \[−0.024, +0.013\] | −0.012 \[−0.019, −0.006\] | +0.019 \[+0.010, +0.029\] |
| E-SC | −0.073 \[−0.081, −0.063\] | −0.043 \[−0.051, −0.035\] | +0.027 \[+0.015, +0.037\] | +0.011 \[−0.005, +0.022\] | −0.006 \[−0.014, +0.002\] | +0.015 \[+0.003, +0.027\] |
| L-SC | −0.059 \[−0.069, −0.044\] | −0.037 \[−0.046, −0.028\] | +0.008 \[−0.005, +0.020\] | −0.016 \[−0.028, +0.002\] | −0.010 \[−0.021, +0.001\] | −0.002 \[−0.016, +0.011\] |
| L-SC-norm | −0.079 \[−0.087, −0.066\] | −0.054 \[−0.063, −0.046\] | +0.024 \[+0.012, +0.035\] | −0.030 \[−0.040, −0.015\] | −0.022 \[−0.030, −0.013\] | +0.009 \[−0.003, +0.022\] |
| ML-SC | −0.095 \[−0.101, −0.066\] | −0.033 \[−0.042, −0.024\] | +0.024 \[+0.012, +0.037\] | −0.061 \[−0.068, −0.030\] | −0.016 \[−0.025, −0.007\] | +0.010 \[−0.003, +0.023\] |
| B-SC | −0.107 \[−0.118, −0.093\] | −0.054 \[−0.064, −0.044\] | +0.021 \[+0.008, +0.033\] | −0.050 \[−0.065, −0.037\] | −0.022 \[−0.032, −0.013\] | +0.007 \[−0.006, +0.021\] |

Exploratory 95% paired question-bootstrap intervals, 2,000 resamples. The bootstrap biases plug-in ECE upwards, so an ECE point estimate can sit near the edge of its own interval. Read Brier, AUROC and the paired differences first. Passage-trained VIPER models − base: every |Δ| ≤ 0.005 and every interval contains 0. Global T − base on E-SC: ECE −0.084 \[−0.094, −0.068\], AUROC +0.012.

## EMeasures and metrics

sequence

Probability of the greedy answer's tokens (stop token included) under the head that generated it. This is the quantity the heads are trained on.

E-SC

Share of the 10 samples whose answer falls in the greedy answer's cluster. Clustering is by exact match after normalisation.

L-SC

Sum of the sequence probabilities of the distinct sampled sequences in the greedy answer's cluster, renormalised over the sampled clusters. This is not the same as "sequence".

L-SC-norm

L-SC with length-normalised log-probabilities (Lamb et al.).

ML-SC

Mean length-normalised likelihood per cluster, renormalised over clusters.

B-SC

Sum of normalised log-likelihoods plus the log of the cluster's share, renormalised over clusters.

ECE

Σb (nb/N)·|acc(b) − conf(b)| over 15 equal-mass (quantile) bins.

Brier

Mean of (confidence − correct)². Combines calibration and discrimination.

AUROC

Probability that a correct answer gets higher confidence than an incorrect one. Post-hoc rescaling with one parameter cannot change it.

## FMMLU (preliminary, paused)

MMLU without reasoning: confidence is the chosen letter's probability renormalised over A–D. 11,988 training questions (test split minus the 2,000 evaluation questions), training accuracy 0.706, evaluation accuracy 0.699. Heads score the base model's answers. Work is paused to focus on TriviaQA.

| Head | ECE ↓ | Brier ↓ | AUROC ↑ | Note |
| --- | --- | --- | --- | --- |
| base | 0.262 | 0.266 | 0.785 | letter confidence 0.96 on average |
| global T | — | — | — | invalid: the optimum sat at the old grid cap T = 3 (grid since widened) |
| Platt | 0.067 | 0.170 | 0.778 |  |
| T(x) | 0.031 | 0.157 | 0.814 | mean T ≈ 6.5 |
| probe | 0.035 | 0.158 | 0.812 |  |
| VIPER | 0.122 | 0.195 | 0.757 | changes 13% of chosen letters; AUROC −0.028 vs base |

## GCode and tests

| File | Role |
| --- | --- |
| training/objective.py | answer confidence and Brier loss |
| training/arms.py | the heads; μ ≡ 0 gradient masks for the VIPER; temperature grid that refuses an optimum on its edge |
| training/loop.py | selection split by hashed id, training loop, best-checkpoint rule |
| orchestration/harvest.py | prompts, greedy answers, grading, train/evaluation exclusion, answer positions |
| models/transformers.py | `head_inputs`: forward pre-hook on `lm_head` |
| storage/states.py | hidden-state cache: chunks, manifest, resume, completion guard |
| analysis/heads.py | compare: metrics, bootstrap, paired differences, answer-change guardrail |
| orchestration/semantic.py | semantic run, now also recording the greedy answer's sequence probability |

630 tests pass, with ruff, pyright and import contracts clean. Key checks:

- Captured head inputs reproduce the model's own scores and generation log-probabilities. The off-by-one is mutation-checked.
- On Qwen2.5-0.5B, the cached confidence equals an independent re-generation to within 2e-6.
- The global-T grid recovers a planted temperature.
- VIPER's μ stays exactly 0, and its checkpoint loads into the evaluation head with identical output.
- An end-to-end harvest → fit → compare test runs on a tiny model.
- The `training/` package cannot import the benchmarks, so labels reach it only through the cache.

## HOpen issues

- **Learning-rate rule (decision pending).** Proposal: one grid {1e-6, 1e-5, 1e-4} for every gradient head, chosen per head on the selection split inside `fit`; 4,000 steps; 3 seeds.
- **T(x) cannot yet generate.** The evaluation head only takes a fixed T or a VIPER. A T(x) option is needed for the on-policy comparison.
- **Training is on the base model's answers.** VIPER changes 14% of answer wordings, so part of its evaluation is on answers it never saw in training. If that matters, regenerate the training answers with VIPER and refit.
- **`madcal semantic` is slow** (≈ 95 min, because it bootstraps every arm in the store). It also overwrites its output and pairs with one reference at a time.
- **Small effects.** The base head's argmax differs on 0.13% of positions (a float32 head on float16 states flips near-ties). 232 training answers (1.1%) hit the 16-token limit. Grader noise: TriviaQA alias matching misses some correct answers.