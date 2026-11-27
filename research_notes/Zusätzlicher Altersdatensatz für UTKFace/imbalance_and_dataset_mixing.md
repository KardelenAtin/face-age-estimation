# Skewed age distributions and combined age datasets: low-effort fixes for a ResNet-50 / EfficientNet-B0 age regressor on UTKFace

Context the numbers have to be read against: the team's UTKFace val split follows the natural, skewed distribution (many 20-29, few 60+). The DIR benchmarks (AgeDB-DIR, IMDB-WIKI-DIR) used in most imbalanced-regression papers have **balanced** val/test sets, so their "All" MAE gives rare ages much more weight than the team's val MAE does. Shot definitions in those benchmarks (1-year bins): many-shot = more than 100 training images per age, medium = 20 to 100, few = fewer than 20 ([Yang et al. 2021](https://arxiv.org/abs/2102.09554)).

## 1. Re-weighting and re-sampling for regression (inverse frequency, square-root inverse, WeightedRandomSampler)

### Takeaway
Square-root-inverse loss weighting is the best documented of the simple options. On AgeDB-DIR it cuts few-shot MAE by about 2.5 years (13.67 to 11.20) and leaves overall MAE on a balanced test set roughly unchanged (7.77 to 7.81). The cost is about 0.5 years more error on the frequent ages. Plain inverse weighting and synthetic oversampling (SMOTER/SMOGN) are worse overall. I found no paper that reports age-estimation numbers for PyTorch's `WeightedRandomSampler` specifically.

### Cited Findings
- AgeDB-DIR (ResNet-50, L1, MAE All / Many / Med / Few): Vanilla 7.77 / 6.62 / 9.55 / 13.67; Inv 7.97 / 7.31 / 8.81 / 11.62; SQInv 7.81 / 7.16 / 8.80 / 11.20 — [Yang et al. 2021, Tables 2 and 9](https://ar5iv.labs.arxiv.org/html/2102.09554)
- IMDB-WIKI-DIR (MAE All / Many / Med / Few): Vanilla 8.06 / 7.23 / 15.12 / 26.33; Inv 8.17 / 7.64 / 12.46 / 22.83; SQInv 7.87 / 7.24 / 12.44 / 22.76 — [Yang et al. 2021, Tables 1 and 8](https://ar5iv.labs.arxiv.org/html/2102.09554)
- Resampling baselines on AgeDB-DIR: SMOTER 8.16 / 7.39 / 8.65 / 12.28 and SMOGN 8.26 / 7.64 / 9.01 / 12.09. Both are worse overall than Vanilla (7.77) and worse on few-shot than SQInv (11.20) — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554)
- Focal-R (an error-dependent loss weighting) gave AgeDB-DIR 7.64 / 6.68 / 9.22 / 13.00, so it barely helps rare ages (few 13.00 vs 13.67) — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554)
- RRT (two-stage: train normally, then freeze the backbone and retrain only the last linear layer with inverse re-weighting): AgeDB-DIR 7.74 / 6.98 / 8.79 / 11.99; IMDB-WIKI-DIR 7.81 / 7.07 / 14.06 / 25.13 — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554); RRT is described as retraining "the last linear layer using inverse re-weighting" in [Ren et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.16427)
- Implementation detail: for Inv, the largest weight was clipped to at most 200 times the smallest — [Yang et al. 2021, App. D.1](https://ar5iv.labs.arxiv.org/html/2102.09554)
- Training setup behind these numbers: ResNet-50, Adam lr 1e-3 (decayed x0.1 at epochs 60 and 80), 90 epochs, batch 256, mainly L1 loss, 224x224, random crop and flip. AgeDB-DIR has 12,208 training images (ages 0-101) and balanced val/test sets of 2,140 images each — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554)
- Age-balanced sampling as a data-level fix: a WACV'22 paper built its training set from four datasets. It compared a random subset (MAE 4.03), age-only balancing (4.06) and age+ethnicity+gender balancing (4.00). Age-only balancing was not better overall than a random subset. No per-age errors were reported — [WACV'22 data-curation paper (arXiv 2009.05283), Table 2](https://arxiv.org/html/2009.05283v6)
- A 2025 underage-detection paper uses age-balanced sampling to give rare age groups equal weight in training. It reports no isolated effect for older adults — [arXiv 2506.10689](https://arxiv.org/html/2506.10689v1)
- MiVOLO (a state-of-the-art face+body age model) trains its age head with a weighted MSE whose weights come from LDS (see question 2). The authors say WeightedMSE gave the best results among the losses they tried — [Kuprashevich & Tolstykh 2023](https://ar5iv.labs.arxiv.org/html/2307.04616)

### Inferences
- On AgeDB-DIR, SQInv trades +0.54 MAE on many-shot ages (6.62 to 7.16) for -2.47 on few-shot ages (13.67 to 11.20). On a balanced test set these roughly cancel. On the team's natural-distribution val set, where most images are 20-39, overall MAE will probably get slightly **worse** (by a few tenths), while MAE for 60+ should improve noticeably. The team should report overall MAE and per-age-group MAE side by side, plus a "balanced MAE" (mean of the per-group MAEs) to show the trade-off.
- Square-root inverse is preferable to full inverse, which hurt overall MAE more (AgeDB-DIR 7.97 vs 7.81, IMDB-WIKI-DIR 8.17 vs 7.87) with about the same few-shot gain.
- `WeightedRandomSampler` with sqrt-inverse weights is the sampling counterpart of SQInv loss weighting. It would show rare images (often only a handful per year above 80) many times per epoch. That makes memorisation more likely, and the team's DEX runs already overfit strongly. Loss weighting with clipped weights is probably the safer choice. This is a judgement call; no paper in this set compares the two directly for age.
- RRT is the cheapest training-based option for this team. Keep the existing checkpoint, freeze the backbone, and retrain only the final linear layer with (sqrt-)inverse weights for a few epochs. That takes minutes, not 40 minutes. In DIR it gave a smaller rare-age gain than SQInv but no overall loss.

### Gaps
- No peer-reviewed age-estimation paper found that reports MAE for `torch.utils.data.WeightedRandomSampler` (or class-balanced sampling) vs loss re-weighting, broken down by age group.
- None of these sources reports numbers on UTKFace with its natural (unbalanced) val/test distribution, which is the team's setting.

## 2. Deep Imbalanced Regression (Yang et al., ICML 2021): LDS and FDS

### Takeaway
LDS (Label Distribution Smoothing) is cheap: weights from a Gaussian-smoothed label histogram, about 10 lines of code, no runtime cost. It gives the largest documented few-shot gain among the simple fixes. On AgeDB-DIR few-shot MAE drops from 13.67 to 10.89, while many-shot gets worse (6.62 to 6.98). FDS (Feature Distribution Smoothing) adds little on top for much more code and about twice the training time, so it is not worth it here.

### Cited Findings
- AgeDB-DIR MAE (All / Many / Med / Few): Vanilla 7.77 / 6.62 / 9.55 / 13.67; +LDS 7.67 / 6.98 / 8.86 / 10.89; +FDS 7.55 / 6.50 / 8.97 / 13.01; +LDS+FDS 7.55 / 7.01 / 8.24 / 10.79. GM (geometric-mean error) Few: 10.75 (Vanilla) vs 7.45 (LDS) vs 6.79 (LDS+FDS) — [Yang et al. 2021, Tables 2/9](https://ar5iv.labs.arxiv.org/html/2102.09554)
- IMDB-WIKI-DIR MAE: Vanilla 8.06 / 7.23 / 15.12 / 26.33; +LDS 7.83 / 7.31 / 12.43 / 22.51; +FDS 7.85 / 7.18 / 13.35 / 24.12; +LDS+FDS 7.78 / 7.20 / 12.61 / 22.19 — [Yang et al. 2021, Tables 1/8](https://ar5iv.labs.arxiv.org/html/2102.09554)
- The "Vanilla+LDS" and "SQInv+LDS" rows are numerically identical in the paper, i.e. LDS is reported together with square-root-inverse weighting of the smoothed density. The best AgeDB-DIR few-shot number in the paper is SQInv+FDS at 9.98 (overall 7.69) — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554)
- LDS mechanics: convolve the empirical label histogram (1-year bins) with a symmetric Gaussian kernel (size 5, sigma 2), then weight each sample by the inverse of that smoothed density (the paper's Algorithm 1 sets w_i = c / p̃(y_i)) — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554)
- Reference code (MIT licence): `get_lds_kernel_window(kernel='gaussian', ks=5, sigma=2)`, then `eff_label_dist = convolve1d(np.array(emp_label_dist), weights=lds_kernel_window, mode='constant')`, then `weights = [np.float32(1 / x) for x in eff_num_per_label]`, then `loss = weighted_mse_loss(preds, labels, weights=weights)` (scipy.ndimage.convolve1d) — [YyzHarry/imbalanced-regression README](https://github.com/YyzHarry/imbalanced-regression)
- FDS mechanics: a feature calibration layer after the last feature map. It keeps running per-label-bin feature means and variances (momentum 0.9, updated once per epoch), smooths them with the same Gaussian kernel, and re-normalises features. Config: `start_update=0, start_smooth=1, kernel='gaussian', ks=5, sigma=2` — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554); [repo README](https://github.com/YyzHarry/imbalanced-regression)
- Cost per epoch on AgeDB-DIR (4x GTX 1080 Ti): training time Vanilla 31.5 s, LDS 34.3 s, FDS 60.5 s — [ConR paper, Table 5](https://arxiv.org/html/2309.06651v4); Vanilla/FDS figures also in [RankSim paper](https://ar5iv.labs.arxiv.org/html/2205.15236)
- Reproduction variance across papers: ConR re-reports AgeDB-DIR LDS as 7.42 / 6.83 / 8.21 / 10.79 and its own vanilla run (batch 64, lr 2.5e-4) as 7.35 / 6.56 / 8.23 / 12.37. Yang et al. report 7.67 for LDS and 7.77 for vanilla — [ConR, Tables 1 and 19](https://arxiv.org/html/2309.06651v4) vs [Yang et al.](https://ar5iv.labs.arxiv.org/html/2102.09554)

### Inferences
- Implementation for the team: compute the training-split age histogram once (ages 0-116, or 0-100 to match DEX), smooth it with a Gaussian (ks=5, sigma=2), take weights proportional to 1/sqrt(smoothed density), normalise to mean 1, optionally clip, and use `(w * (pred - y).abs()).mean()` instead of L1. This is about 10-15 lines in train.py. The Gaussian can be built with numpy, which avoids adding scipy if it is not already in requirements.txt (the project rules forbid new packages without asking).
- The smoothing matters for UTKFace because counts above about 85 are tiny and noisy. Raw 1/count weights would give single images huge weights; smoothing and clipping fix that.
- The differences between papers' vanilla baselines (7.35 vs 7.77 on the same benchmark) are as large as most method gains. This shows how strongly hyperparameters such as batch size and learning rate affect the result. For the team, any LDS run must use exactly the "step 3" settings (AdamW, lr 1e-4, weight decay 1e-4, cosine, webcam augmentation, 20 epochs, seed 42) to be a fair one-change comparison.
- FDS is not recommended: about 2x epoch time, a custom layer with running statistics, and on AgeDB-DIR alone it barely helps few-shot (13.01 vs 13.67).

### Gaps
- No DIR result on UTKFace or with an EfficientNet backbone; no result with 20-epoch fine-tuning from ImageNet weights (the DIR papers train 90 epochs).
- How LDS interacts with DEX cross-entropy (101 classes) is not reported. The analogous step would be class-weighted cross-entropy.

## 3. Balanced MSE (CVPR 2022), RankSim (ICML 2022), ConR (ICLR 2024): gains and effort

### Takeaway
All three beat LDS on AgeDB-DIR few-shot MAE by roughly 1 year, but each needs more code and more hyperparameters, and the comparisons use different baselines (batch size and learning rate). For a 2-run budget, RankSim or ConR on top of SQInv/LDS is the "ambitious second run". Balanced MSE is the easiest of the three to code but is defined for MSE, not L1, and it degrades frequent ages.

### Cited Findings
- **Balanced MSE** on IMDB-WIKI-DIR (MAE All / Many / Med / Few): Vanilla 8.06 / 7.23 / 15.12 / 26.33; BMC 8.08 / 7.52 / 12.47 / 23.29; GAI 8.12 / 7.58 / 12.27 / 23.05; RRT+LDS 7.79 / 7.08 / 13.76 / 24.64. Balanced MAE (bMAE) All: 13.92 (Vanilla) vs 12.69 (BMC) — [Ren et al. 2022, Table 1](https://ar5iv.labs.arxiv.org/html/2203.16427)
- Balanced MSE on AgeDB-DIR (GAI variant, MAE only): 7.57 / 7.46 / 8.40 / 10.93 — [ConR, Table 7](https://arxiv.org/html/2309.06651v4)
- BMC (batch-based Monte Carlo) needs no label prior. The loss is L = -log N(y; ŷ, σ²I) + log Σ_batch N(y_i; ŷ, σ²I), which equals a softmax cross-entropy over the batch's labels with temperature τ = 2σ². σ is a learnable parameter added to the optimiser, and "no additional hyper-parameter tuning is required". Code: github.com/jiawei-ren/BalancedMSE — [Ren et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.16427)
- On IMDB-WIKI-DIR, Balanced MSE was applied as a **last-layer retraining**: the backbone was frozen and the linear head re-initialised and trained 30 epochs at lr 1e-4 — [Ren et al. 2022](https://ar5iv.labs.arxiv.org/html/2203.16427)
- Trade-off stated by the authors: "larger σnoise trades the performance towards tail labels" — [Ren et al. 2022, App. F.1](https://ar5iv.labs.arxiv.org/html/2203.16427)
- **RankSim** on AgeDB-DIR (MAE All / Many / Med / Few): Vanilla+RankSim 7.13 / 6.51 / 8.17 / 10.12; SQInv+RankSim 6.91 / 6.34 / 7.79 / 9.89; LDS+RankSim 6.99 / 6.38 / 7.88 / 10.23; LDS+FDS+RankSim 7.03 / 6.54 / 7.68 / 9.92 — [Gong et al. 2022, Table 2](https://ar5iv.labs.arxiv.org/html/2205.15236)
- RankSim on IMDB-WIKI-DIR: Vanilla+RankSim 7.72 / 6.93 / 14.48 / 25.38; SQInv+RankSim 7.42 / 6.84 / 12.12 / 22.13 — [Gong et al. 2022, Table 1](https://ar5iv.labs.arxiv.org/html/2205.15236)
- RankSim mechanics: within each batch (sampled so each label occurs at most once), the ranking of label similarities (negative absolute distance) should match the ranking of feature similarities (cosine). Gradients come from blackbox differentiation of sorting (Vlastelica et al. 2020). Hyperparameters for age: γ = 100 (loss weight), λ = 2. Overhead 38.8 s vs 31.5 s training per epoch — [Gong et al. 2022](https://ar5iv.labs.arxiv.org/html/2205.15236)
- Caveat: RankSim's AgeDB-DIR runs used batch 64 and lr 2.5e-4, while the baselines are quoted from Yang et al. (batch 256, lr 1e-3) — [Gong et al. 2022](https://ar5iv.labs.arxiv.org/html/2205.15236). ConR's own vanilla run with batch 64 / lr 2.5e-4 already reaches 7.35 / 6.56 / 8.23 / 12.37 — [ConR, Table 19](https://arxiv.org/html/2309.06651v4)
- **ConR** on AgeDB-DIR: ConR-only 7.20 / 6.50 / 8.04 / 9.73; LDS+ConR 7.16 / 6.61 / 7.97 / 9.62; RankSim+ConR 6.84 / 6.31 / 7.65 / 9.72; LDS+FDS+RankSim+ConR 6.81 / 6.32 / 7.45 / 9.21 (best). IMDB-WIKI-DIR ConR-only 7.33 / 6.75 / 11.99 / 22.22 — [Keramati et al., ICLR 2024, Tables 1-2](https://arxiv.org/html/2309.06651v4)
- ConR mechanics and cost: an InfoNCE-style contrastive regulariser that needs **two augmented views per image**. Hyperparameters for age: τ = 0.2, ω = 1, α = 1, β = 4, pushing weight η scaled by density-based weights. Training time 33.4 s per epoch vs 31.5 s vanilla on AgeDB-DIR. Code at github.com/BorealisAI/ConR — [ConR](https://arxiv.org/html/2309.06651v4); [repo](https://www.github.com/BorealisAI/ConR)
- Reported relative gains of adding ConR are small, for example vs RankSim on AgeDB-DIR: 1.62% (All) and 3.49% (Few) — [ConR](https://arxiv.org/html/2309.06651v4)

### Inferences
- Against ConR's comparable vanilla (7.35 / few 12.37), ConR-only reaches few 9.73 (-2.6 years) with **no loss on many-shot** (6.50 vs 6.56). That is the only method here that improves rare ages without hurting frequent ages. It needs two views per batch (double forward pass on the augmented images) and a custom loss with 4 hyperparameters, which is harder to explain line by line in an oral exam.
- RankSim also does not hurt many-shot ages (6.51 vs 6.62). But part of its reported gain may come from the smaller batch and lower learning rate, not the method.
- Balanced MSE is attractive as a head-only retrain (minutes of compute). However, it replaces L1 with an MSE-type likelihood, so a comparison against the team's L1 baseline changes two things at once (loss type and balancing). It also clearly raises many-shot error (IMDB-WIKI-DIR Many 7.23 to 7.52), which would show up in the team's natural-distribution val MAE.
- For a student project, SQInv/LDS weighting is the defensible "one change" experiment. These methods are better cited as related work and future work.

### Gaps
- None of these methods has been reported on UTKFace's natural test distribution or with short (20-epoch) fine-tuning.
- I found no independent reproduction with a uniform hyperparameter setting across all methods. Other later DIR papers (e.g. [arXiv 2503.00876](https://arxiv.org/pdf/2503.00876), [arXiv 2508.16973](https://arxiv.org/pdf/2508.16973)) appeared in search results but were not checked.

## 4. Post-hoc fixes without retraining (calibration, bias correction, prior correction for DEX)

### Takeaway
"Regression to the mean" (young people over-estimated, old people under-estimated) is well documented. The standard correction comes from brain-age research and uses the person's **true** age, so it cannot be used in a demo. A legitimate variant fits a mapping from predicted age to corrected age on the val set only. It removes the age-dependent bias but typically increases variance, so overall MAE may not improve. For DEX, post-hoc logit adjustment (subtracting a scaled log of the training age prior from the logits) is a zero-training option with strong evidence in long-tail classification but no published evidence for age estimation that I could find.

### Cited Findings
- Systematic bias of ML regression: "predictions for large-valued outcomes tend to be negatively biased (underestimating actual values), while those for small-valued outcomes are positively biased (overestimating actual values)". The authors propose a constrained-optimisation correction (arXiv preprint, no venue listed) — [Lee & Chen 2024](https://arxiv.org/abs/2405.15950)
- The same paper (per its text as shown in search snippets, not the abstract) notes that reducing this bias "may lead to increased variance in model predictions, potentially raising the RMSE" — [Lee & Chen 2024](https://arxiv.org/pdf/2405.15950)
- Common brain-age linear correction: fit the bias against chronological age on training data (ŷ_corr = (ŷ_raw - α)/β with α intercept, β slope), then apply it to test data. One paper notes that this "may not be appropriate for evaluating brain age estimation, because the chronological age of the test data is the estimation target" — [Cascade networks brain-age paper, arXiv 2106.03052](https://arxiv.org/pdf/2106.03052) (attribution via search snippet)
- An alternative avoids a post-hoc stage: a skewed loss that corrects the bias in a single training stage — [Skewed loss for brain age, PMC7615262](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7615262/)
- Logit adjustment (Menon et al., ICLR 2021): shift each class logit by a term based on the log of the label prior, "either applied post-hoc to a trained model, or enforced in the loss during training". It trades a little head-class accuracy for tail-class gains — [Menon et al. 2021](https://arxiv.org/abs/2007.07314); [ICLR slides](https://iclr.cc/media/Slides/iclr/2021/virtual(05-16-00)-05-16-00UTC-2675-long-tail_learn.pdf)
- A community PyTorch implementation reports post-hoc adjustment raising CIFAR-10-LT accuracy from 0.7127 to 0.7816 (classification, not age) — [logit-adj-pytorch](https://github.com/Chumsy0725/logit-adj-pytorch)

### Inferences
- **Do not use test labels for correction.** Any correction must be fitted on val and must be a function of the prediction only, so the demo can apply it.
- Two honest post-hoc variants for the regressor, both fitted on val:
  1. **Calibration curve (y vs ŷ).** Plot the mean true age per predicted-age bin. If the curve lies above the diagonal for high predictions (true age is systematically higher when the model says 60+), a linear fit or isotonic regression of y on ŷ will help on val. If the model already approximates E[y|x] well, this map is close to the identity and gains will be small.
  2. **"De-shrinking"**: regress ŷ on y on val and invert (ŷ_corr = (ŷ - α)/β). This removes the "young over / old under" pattern per true-age group, which makes per-group results look fairer. It amplifies noise, so overall MAE will likely stay the same or rise. That matches the bias-variance trade-off reported by Lee & Chen.
  Both cost no GPU time and can be evaluated in evaluate.py. Fit on val and report on test exactly once.
- **DEX prior correction (zero training):** DEX's softmax output is proportional to p(x|age)·p(age), and p(age) is the skewed UTKFace training prior. Logits_adj = logits - τ·log p_train(age), with τ ∈ [0, 1] tuned on val, before softmax and the expected value, pushes estimates away from the 20-29 peak. With τ = 1 this is the "balanced" posterior. τ should be chosen on val, because full removal likely hurts the majority ages. This is standard Bayes reasoning plus Menon et al.'s method; I found no paper applying it to DEX age estimation.
- These post-hoc fixes also change the demo's age range (HALFWIDTH / age_range), whose ~69% coverage was calibrated on uncorrected predictions. It would need re-checking.

### Gaps
- No peer-reviewed facial-age paper found that reports per-age MAE before/after linear, isotonic or per-predicted-bin bias correction. The evidence comes from brain-age regression and long-tail classification.
- A 2026 facial-age preprint (1.45M in-house images, MAE 2.94) appeared in searches, but its abstract does not discuss age-dependent bias or calibration — [arXiv 2609.05638](https://arxiv.org/abs/2609.05638).

## 5. Combining age datasets: what it achieves, label inconsistency and domain shift

### Takeaway
More (and more diverse) training data is the single most influential factor in the age-estimation benchmarks: pre-training on IMDB-WIKI lowers UTKFace MAE from 4.75 to 4.38 for ResNet-50, and a large age-balanced, crowd-labelled dataset (LAGENDA) gives better UTKFace results than training on UTKFace itself. But datasets transfer poorly to each other (UTKFace-trained models score 8-11 MAE on IMDB-clean/LAGENDA), labels differ (real vs. apparent age), and I found **no study that measures per-age MAE on the original test set before vs. after adding a dataset rich in older faces**.

### Cited Findings
- Paplham & Franc (CVPR 2024, ResNet-50 benchmark): UTKFace MAE (cross-entropy) **4.38** with IMDB-WIKI pre-training, **4.75** with ImageNet, **5.32** from scratch; "the pretraining data appear to be the most influential factor"; with pre-training, "none of the methods is significantly better than the cross-entropy" — [Paplham & Franc 2024](https://ar5iv.labs.arxiv.org/html/2307.04570)
- Same paper: a FaRL backbone (pre-trained on 50M LAION face images) + MLP reaches 3.87 MAE on UTKFace; "The best cross-dataset results are achieved by training on either UTKFace or CLAP2016"; worst when training on AFAD or MORPH. UTKFace-trained (IMDB-pretrained, CE) tested on AgeDB 6.61, AFAD 5.51, CACD2000 6.56, CLAP2016 4.82, FG-NET 4.78, MORPH 5.09; models trained elsewhere tested on UTKFace: from AgeDB 8.45, CLAP2016 5.74, MORPH 8.97, AFAD 12.10 (values read from a flattened table) — [Paplham & Franc 2024](https://ar5iv.labs.arxiv.org/html/2307.04570)
- Same paper, label quality of the extra dataset matters: IMDB-WIKI with EM-CNN-cleaned vs FP-Age-cleaned labels gave 8.31 vs 6.26 MAE on UTKFace (Table 7; overall 6.28 vs 6.36) — [Paplham & Franc 2024](https://ar5iv.labs.arxiv.org/html/2307.04570)
- MiVOLO / LAGENDA: VOLO-D1 face-only age model trained on **LAGENDA train** → UTKFace **3.90** MAE (CS@5 72.25) vs trained on **UTKFace** → UTKFace **4.23** (69.72); UTKFace-trained → IMDB-clean 8.59, → LAGENDA test 11.16; IMDB-clean-trained → UTKFace 5.28. MiVOLO-D1 face+body trained on LAGENDA → UTKFace 3.70 — [Kuprashevich & Tolstykh 2023](https://ar5iv.labs.arxiv.org/html/2307.04616)
- Caveat on those UTKFace numbers: MiVOLO uses the Berg et al. split restricted to **ages 21-60** (13,144 train / 3,287 test), i.e. it excludes exactly the young and old ages the team cares about — [Kuprashevich & Tolstykh 2023](https://ar5iv.labs.arxiv.org/html/2307.04616)
- LAGENDA: 67,159 images / 84,192 persons from Open Images, 10 crowd votes per face, weighted aggregation (MAE 3.47 vs 4.77 for plain mean), "balanced the dataset by age distribution using 5-year groups", yet "a lack of data in the higher age ranges, particularly around 80 years and beyond", which contributes most of the MAE; the ~500k LAGENDA **training** set is proprietary; no dataset merging was performed (each training set used separately) — [Kuprashevich & Tolstykh 2023](https://ar5iv.labs.arxiv.org/html/2307.04616)
- Label inconsistency, real vs. apparent: MiVOLO's crowd annotators had mean MAE 7.22 vs. real age on IMDB-clean control tasks; example of an actress whose crowd-estimated age missed her real age by 16.17 years — [Kuprashevich & Tolstykh 2023](https://ar5iv.labs.arxiv.org/html/2307.04616). APPA-REAL is the common dataset with both real and apparent labels (mentioned in related work, e.g. [WACV'22 data-curation paper](https://arxiv.org/html/2009.05283v6)).
- Follow-up: MiVOLO trained on an extended LAGENDA reports 3.97 MAE on IMDB-clean and 3.65 on LAGENDA test (via search summary) — ["Beyond Specialization" (2024), MiVOLO authors](https://arxiv.org/abs/2403.02302)
- Combined training (WACV'22): pool of APPA-REAL (7,591), MORPH-2 (55,000), UTKFace (20,000), Mega Asian (40,000), curated to 107,404 images, IMDB-WIKI pre-training. Single-dataset models transfer poorly (UTKFace-trained: 5.23 on its own test, 8.07 average on the others; MORPH-2: 2.69 vs 10.10). Combined/curated training: average of single models 5.05 → combined random subset 4.03 → age+sensitive-attribute balanced 4.00 (evaluated on held-out benchmarks). "benchmark datasets show fundamentally different distribution of features and camera settings"; no per-age-group errors reported — [WACV'22 data-curation paper, arXiv 2009.05283](https://arxiv.org/html/2009.05283v6)
- Data scarcity at old ages is structural: even age-estimation datasets contain few older adults and very few of the oldest old — [2021 study of age representativeness, arXiv 2103.09058](https://ar5iv.labs.arxiv.org/html/2103.09058); a 2025 paper's per-bin table shows MAE 9.56 for ages 65-69 (56 samples) vs 1.62 for 15-19 (5,961 samples) (via search summary) — [arXiv 2502.04852](https://arxiv.org/pdf/2502.04852)
- Cross-dataset bias is an active topic (e.g. a "flatter loss" for cross-dataset bias mitigation) — [arXiv 2010.10368](https://ar5iv.labs.arxiv.org/html/2010.10368) (not examined in detail)

### Inferences
- The strongest, best-sourced effect of extra data is **pre-training/representation** (~0.4 MAE on UTKFace from IMDB-WIKI pre-training, ResNet-50), not targeted "add old faces". This needs a very large download (IMDB-WIKI ~500k images), which the project rules forbid without asking, and more than 40 min of GPU time.
- Adding a smaller dataset with many older faces (e.g. AgeDB, ages up to 101; or APPA-REAL) to the **training split only** is plausible to help 60+ errors because few-shot error falls steeply with sample count (see per-bin numbers above), but: (a) label semantics differ (UTKFace's labels are real age, scraped from the web; crowd-labelled sets are apparent age), (b) crop/alignment differ and must be redone with the same MediaPipe/5%-margin pipeline, (c) the extra dataset will shift the label prior, so overall val MAE on UTKFace can go up even if 60+ improves. No paper found quantifies this for the original test set.
- UTKFace transfers comparatively well to other datasets (Paplham & Franc), so it is a reasonable "core" dataset; the extra dataset should be treated as auxiliary.

### Gaps
- No source found that reports per-age-group MAE on an unchanged UTKFace (or any) test set before vs. after adding an external dataset with more older people.
- Whether the public LAGENDA benchmark (test) set may be used for training, and its licence, was not checked.
- FP-Age / IMDB-Clean (Lin et al.) original paper was not fetched; only cited via MiVOLO (FP-Age 4.68 MAE on IMDB-clean) and Paplham & Franc.
- Whether UTKFace overlaps (duplicate images or identities) with other public age datasets was not verified in this session.

## 6. Practical recipe for this setup, and pitfalls

### Takeaway
Best effort-to-gain ratio: (0) free post-hoc analysis on val (calibration curve; DEX prior/logit adjustment), (1) one training run of L1 regression with **square-root-inverse LDS weights** (Gaussian ks=5, σ=2, weights clipped and normalised), everything else identical to the "step 3" run, optionally (2) a cheap head-only retrain (RRT-style) or one RankSim/ConR run if time remains. Expect better 40+/60+ MAE and possibly slightly worse overall val MAE on UTKFace's natural distribution; report both.

### Cited Findings
- Effect sizes to expect (balanced test sets, ResNet-50): SQInv+LDS on AgeDB-DIR few-shot 13.67 → 10.89, many-shot 6.62 → 6.98, All 7.77 → 7.67 — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554); RankSim/ConR give another ~1 year on few-shot (SQInv+RankSim 9.89; ConR-only 9.73) — [RankSim](https://ar5iv.labs.arxiv.org/html/2205.15236), [ConR](https://arxiv.org/html/2309.06651v4)
- LDS costs almost nothing at training time (34.3 s vs 31.5 s per epoch on AgeDB-DIR) — [ConR, Table 5](https://arxiv.org/html/2309.06651v4)
- RRT-style head-only retraining with inverse weights is a recognised baseline (AgeDB-DIR few 13.67 → 11.99 at unchanged All 7.74) — [Yang et al. 2021](https://ar5iv.labs.arxiv.org/html/2102.09554)
- Evaluation rules from the age-estimation benchmark paper: all model development and hyperparameter tuning only on the validation set; subject-exclusive splits (same person in train and test "introduces a bias, resulting in overly optimistic evaluation outcomes"); change one component at a time and describe the setup precisely; state any extra pre-training data — [Paplham & Franc 2024](https://ar5iv.labs.arxiv.org/html/2307.04570)
- Method differences in age estimation are often not statistically significant once a good pre-training is used — [Paplham & Franc 2024](https://ar5iv.labs.arxiv.org/html/2307.04570)
- Hyperparameters alone shift AgeDB-DIR vanilla from 7.77 to 7.35 MAE — [Yang et al.](https://ar5iv.labs.arxiv.org/html/2102.09554) vs [ConR Table 19](https://arxiv.org/html/2309.06651v4)

### Inferences
- **Concrete recipe (fits 1-2 runs of ~40 min):**
  1. *No training (evaluate.py, val only):* plot mean true age vs. predicted-age bin; try linear/isotonic y-on-ŷ calibration and, for DEX, logit adjustment `logits - τ·log(prior)` with τ ∈ {0.25, 0.5, 0.75, 1}; pick on val, report on test once.
  2. *Run 1:* `--loss-weighting lds` (or similar flag): weights ∝ 1/sqrt(Gaussian-smoothed histogram of training ages), normalise to mean 1, clip (e.g. max/min ≤ 200 as in DIR or tighter), weighted L1; identical settings to step 3 (`--augment webcam --weight-decay 1e-4 --lr-schedule cosine`, 20 epochs, seed 42, same split). Compare per age group (0-9 … 80+), overall MAE, and a balanced MAE (mean over groups); also check the age-range hit rate (age_range) per group.
  3. *Optional run 2:* the same weighting for DEX (class-weighted cross-entropy) or for EfficientNet-B0, or a head-only RRT retrain from the existing checkpoint (minutes). RankSim/ConR only if the team can explain the extra code.
- **Pitfalls:**
  - Keep the original seed-42 70/15/15 UTKFace split untouched; any external data goes only into the training split; never tune weights/τ on test.
  - UTKFace has no identity labels, so the random split may already put the same person in train and val/test (Paplham & Franc's warning applies); this inflates all numbers equally, but should be stated in the paper.
  - When adding external datasets, deduplicate against UTKFace val/test (e.g. perceptual hashing) because web-scraped age datasets can share images; re-crop with the same MediaPipe pipeline; note real vs. apparent age labels; clip ages to 0-100 for DEX as before.
  - Single runs: differences of a few tenths of a year in overall MAE are within run-to-run noise (the team has no seed repeats); emphasise the per-group shifts (e.g. 60+ under-estimation from about -6 years toward 0) rather than small overall changes.
  - Re-weighting changes the demo's age-range calibration (≈69 % hit rate was measured on the unweighted models); re-measure coverage after any change.
  - Do not compare against DIR papers' "All" MAE directly: their test sets are balanced, UTKFace val is not.

### Gaps
- No published experiment matches this exact setting (UTKFace, natural test distribution, 20-epoch AdamW fine-tuning, L1 + LDS); the expected size of the 60+ improvement on UTKFace is therefore an extrapolation from AgeDB-DIR/IMDB-WIKI-DIR.
- Run-to-run variance for these methods at UTKFace scale was not found; the DIR papers report single numbers.
