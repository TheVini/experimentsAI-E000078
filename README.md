# E000078 — Ensembles of ternary CNNs against one dense CNN and one wide ternary CNN at equal total bits on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000078 |
| Techniques | absmean ternary weights (BitNet b1.58), deep ensembles (averaged softmax), equal total bit budget (log2 3 bits per ternary weight, 16 bits per dense weight), non-inferiority test, independent tuning draws per arm, same-length tuning |
| References | [1], [2], [3] |
| Pros / cons | + Pre-registered thresholds, a primary ensemble size (N = 4) fixed before the run and a reduced-protocol marker; five arms each tuned with 8 independent trials of 2 tuning seeds at the final length, 8 final seeds, equal counted bits verified within 1% (realized 1.416 to 1.433 Mbit); Shows a clear, large effect against the dense baseline (+4.17 pp at N = 4) and a non-inferiority result against the strongest single network at the same counted bits, and maps the ensemble size: N = 2 best (90.68%), N = 4 equal to the single wide ternary CNN, N = 8 clearly worse; Reports the bits that the budget leaves out (full-precision parts of every member) and member accuracy, so the cost of ensembling can be judged / − Exploratory by design: 8 seeds and 8 trials of 2 tuning seeds per arm instead of 10 and 12 of 3, so each arm's tuned optimum is noisy (best validation accuracy exceeds the median by 0.8 to 2 pp); The budget counts only the five inner layers; counting the full-precision parts of each member the ensembles use more bits (+20% for N = 4 against the dense CNN) and several times the training and inference compute, so 'equal bits' is true only for the counted layers; The dense baseline at width 0.5 is weak (85.97%) and gives the ensembles a large margin; the ensembles are tuned as single members, not as ensembles; one small CNN, one dataset, one training length and softmax averaging only |
| Potential benefits | A concrete data point for memory-constrained deployment of ternary networks: at a fixed counted-bit budget a small ensemble of 2 to 4 ternary CNNs matches or slightly exceeds one wide ternary CNN and far exceeds a dense CNN, while an ensemble of 8 too-narrow members does not |
| Processing time | 04:40:51 |
| Conclusion | Suggestive, exploratory (8 seeds and 8 trials of 2 tuning seeds per arm instead of 10 and 12 of 3): H1 is supported. At equal total counted bits (the budget of the dense CNN at width 0.5, 16 bits per weight; ternary weights at log2 3 bits) an ensemble of 4 absmean-ternary CNNs of width 0.79 reached 90.14 +- 0.17% on CIFAR-10 against 85.97 +- 0.13% for the dense CNN (A_4: +4.17 pp [4.00, 4.34], Holm p < 1e-15) and was not worse than the single wide ternary CNN (width 1.59, 90.31 +- 0.23%) by more than 0.5 pp (B_4: -0.17 pp [-0.39, +0.05], non-inferiority Holm p = 0.006). The pre-registered claim is about the dense baseline and about non-inferiority, not about a gain over the single wide ternary CNN: ensembles of 4 did not beat it (exploratory -0.17 pp, interval includes 0); only the ensemble of 2 did (+0.37 pp [0.14, 0.59], exploratory), and the ensemble of 8 members of width 0.56 lost 1.94 pp [1.74, 2.13] to it (B_8 not shown) because each member is weak (85.0%). My expectation for the single wide ternary CNN was right (90.3%) but the dense CNN at width 0.5 reached only 85.97% (I expected 87.5 to 88.5), which enlarges A. Limits: the budget counts only the five inner layers; the full-precision first convolution and classifier of every member are not counted and total 0.05, 0.17, 0.24, 0.34 and 0.48 Mbit for dense, single, 2, 4 and 8 members (16 bits each), so with them the ensemble of 4 uses 20% more bits than the dense CNN and 10% more than the single wide ternary CNN; compute is several times larger (323 s against 34 s per seed); one small CNN, one dataset. |
| Concluded on | 2026-12-27 |
| Fields that may benefit | image classification, low-bit neural networks, ensembles |
| Relevance at conclusion | 2.35N 2.5 · E 2.5 · R 3 · T 1.25 · A 1.5 · C 3 |
| Relevance at last commit | 2.35N 2.5 · E 2.5 · R 3 · T 1.25 · A 1.5 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25701665](https://doi.org/10.5281/zenodo.25701665) (all versions); v1.0.0: [10.5281/zenodo.25701666](https://doi.org/10.5281/zenodo.25701666) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000078](https://huggingface.co/datasets/Vigomba/experimentsAI-E000078) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-27 · ERS at conclusion: 2.35 · ERS at last commit: 2.35 · Total processing time: 04:40:50 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · EXPLORATORY (reduced protocol: 8 seeds, 8 tuning draws; full protocol: 10 seeds, 12 tuning draws) · Queue of 2026-12-23 (completing the count) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000078` before the first tuning run.

## 1. Intention and hypothesis

E000083 counted the bits of ternary and pruned CIFAR-10 CNNs at equal budgets. A second way to spend a bit budget is to split it over several small networks and average their predictions. For full-precision networks, the best use of a fixed parameter count is often an ensemble of thinner networks rather than one wide network [1]; ensembles of binary networks improve accuracy, but their memory grows with the number of members, so they are not compared with a single larger network at equal total bits [2]. The two searches of 2026-12-27 found no comparison of an ensemble of ternary networks with a single dense network and with a single wide ternary network at equal total bits.

- **Data and models:** CIFAR-10 (50 000 training images, 10 000 test images, per-channel normalisation, flip-and-crop augmentation), the CNN of E000007 (conv 64-64-128-128 with batch norm and max-pooling, a 2-layer head of width 256, linear classifier) with every width multiplied by a width multiplier; AdamW with one-cycle schedule (15% warm-up), batch 256, bf16 autocast, 30 epochs. The counted weights are those of the three inner convolutions and the two head layers (356 352 at width 1); the first convolution, the classifier, batch norms and biases stay in full precision and are not counted in the budget (as in E000083); they are reported separately in the results (the ensembles carry N copies of them, which favours the ensembles in the budget and is a limitation).
- **Budget:** the bits of the dense CNN at width 0.5 with 16 bits per counted weight (about 1.43 Mbit). Ternary weights (absmean, straight-through estimator) cost log2 3 = 1.585 bits; the width multiplier of each ternary arm solves members x 1.585 x counted weights(width) = budget (realized bit counts within 1% of the budget).
- **Arms (5):** `dense` (1 member, width 0.5, 16 bits); `single` (1 ternary member, width 1.59); `ens2`, `ens4`, `ens8` (2, 4 and 8 ternary members of width 1.121, 0.793 and 0.561, softmax outputs averaged; members are trained independently with different seeds).
- **Tuning (equal budget per arm, same length as the final run):** 8 independent random-search trials per arm for the member network (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each trained for 30 epochs with the 2 tuning seeds 1000 and 1001 on the fixed 45 000/5 000 split (permutation seed 12345), score = mean validation accuracy of the single member; the ensemble arms use the tuned member configuration of their own width. 5 x 8 x 2 = 80 tuning runs (member trainings).
- **Final runs:** 8 seeds per arm (0 to 7), 30 epochs on the full 50 000-image training set, test accuracy of the ensemble (mean of the member softmax outputs) at the last epoch; the members of an ensemble seed s use the training seeds 100 s + j; a diverged member is counted and contributes a uniform distribution; 40 ensemble runs (16 member trainings per seed).
- **EXPLORATORY (reduced protocol):** the full protocol would use 10 seeds and 12 trials of 3 tuning seeds per arm, about 6 GPU hours; this version uses 8 seeds and 8 trials of 2 tuning seeds (above the floor of the exploratory policy of 2026-12-24 in `docs/rigor-checklist.md`), about 4 GPU hours. Same-length tuning, independent draws and the thresholds are not relaxed.
- **Confirmatory (Holm over 6):** for N in {2, 4, 8}: A_N: acc(ens_N) - acc(dense) > +0.5 pp (one-sided Welch-Satterthwaite test, H0: difference <= +0.5); B_N: acc(ens_N) - acc(single) > -0.5 pp (non-inferiority, one-sided, H0: difference <= -0.5). **H1** = A_4 and B_4 both shown (N = 4 is the primary ensemble size, fixed before the run; the other N are in the Holm family but do not decide H1). The margin of 0.5 pp is from the queue entry.
- **Exploratory (uncorrected):** superiority of each ensemble over the single wide ternary CNN (95% interval), single against dense, mean member accuracy and the ensemble gain over its members (the interval treats the two series as independent although they are paired by seed, so it is conservative), negative log-likelihood, realized bits including the full-precision parts, seconds per seed, divergences.
- **Expectation written before the run:** the dense CNN at width 0.5 should reach about 87.5 to 88.5%, the single wide ternary CNN about 89.5 to 90.3% (E000083 found the 3-bit ternary CNN at 89.8% at 15-epoch tuning and 30-epoch final runs), and a 4-member ensemble of narrow ternary members about 89.5 to 90.5%; A_4 is likely shown, B_4 (non-inferiority to the single wide ternary CNN within 0.5 pp) is about even odds, so I put H1 at about 45%. Ensembles of 8 members of width 0.56 may lose to the 4-member ensemble because each member is weak (the queue risk note: the result depends on the bit count).
- **Disclosure:** the analysis was tested on synthetic data; after the pre-registration commit and before any tuning or final run I ran a 2-epoch test of each of the 5 arms with one fixed untuned configuration (accuracies at 2 epochs and the realized bit counts recorded in `logs/runs.jsonl`, not used for any decision); I know the E000083 results.
- **Literature (two real searches, 2026-12-27):** ensembles of ternary or binary networks against a single larger network at equal memory [1, 2]; ensembles of many small networks at a fixed memory budget [1]; none compares ensembles of ternary networks with a dense and a wide ternary network at equal total bits.

## 2. Methodology

### 2.1 Data
CIFAR-10 (about 170 MB), downloaded by torchvision on first use; the tuning split is the fixed 45 000/5 000 split of E000007.

### 2.2 Models and schedule
As described above (`src/model.py`, `src/data.py`, `src/main.py`).

### 2.3 Reproduce
```bash
cd experiments/E000078-ternary-ensembles-equal-bits
uv sync --frozen && bash scripts/reproduce.sh
```
CIFAR-10 (about 170 MB) is downloaded by torchvision on first use.

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

**Suggestive, exploratory (reduced protocol: 8 seeds, 8 tuning draws; full protocol: 10 seeds, 12 tuning draws).** Numbers from `scripts/analyze.py` (`results/summary.md`). 40 final ensemble runs (8 seeds in each of 5 arms; 16 member trainings per seed), 0 diverged members; 5 arms x 8 trials x 2 tuning seeds = 80 tuning runs at 30 epochs; tuned configurations in `configs/best_*.yaml`. Realized counted bits are 1.416 to 1.433 Mbit, within 1% of the budget of 1.425 Mbit.

### 3.1 Accuracy at equal counted bits and the confirmatory contrasts

Test accuracy (%) of the ensemble (mean of member softmax outputs), mean +- std over 8 seeds; member = mean accuracy of one member; NLL in nats; bits in Mbit (counted weights; other parameters at 16 bits in brackets)

| Arm | Members | Ensemble acc. | Member acc. | NLL | Counted Mbit (other) | Train s / seed | Diverged members | Tuning best val / median val |
|---|---|---|---|---|---|---|---|---|
| dense | 1 | 85.97 +- 0.13 | 85.97 | 0.420 | 1.425 (0.053) | 34 | 0 | 85.51 / 84.69 |
| single | 1 | 90.31 +- 0.23 | 90.31 | 0.320 | 1.433 (0.168) | 187 | 0 | 90.23 / 88.80 |
| ens2 | 2 | 90.68 +- 0.18 | 89.25 | 0.277 | 1.416 (0.237) | 230 | 0 | 88.81 / 87.94 |
| ens4 | 4 | 90.14 +- 0.17 | 87.71 | 0.297 | 1.431 (0.336) | 323 | 0 | 87.02 / 85.20 |
| ens8 | 8 | 88.37 +- 0.09 | 85.01 | 0.360 | 1.430 (0.476) | 452 | 0 | 84.37 / 83.14 |

Confirmatory contrasts (Holm over 6)

| Contrast | Estimate [95% CI] (pp) | p (one-sided) | p (Holm) | Shown? |
|---|---|---|---|---|
| A_2: ens2 - dense > +0.5 | +4.71 [+4.53, +4.88] | 1.4e-16 | 8.403e-16 | yes |
| B_2: ens2 - single > -0.5 (non-inferior) | +0.37 [+0.14, +0.59] | 5.369e-07 | 1.611e-06 | yes |
| A_4: ens4 - dense > +0.5 | +4.17 [+4.00, +4.34] | 1.773e-16 | 8.863e-16 | yes |
| B_4: ens4 - single > -0.5 (non-inferior) | -0.17 [-0.39, +0.05] | 0.00306 | 0.006119 | yes |
| A_8: ens8 - dense > +0.5 | +2.40 [+2.28, +2.53] | 8.472e-14 | 3.389e-13 | yes |
| B_8: ens8 - single > -0.5 (non-inferior) | -1.94 [-2.13, -1.74] | 1 | 1 | no |

H1 (A_4 and B_4 both shown): **supported**

Exploratory (uncorrected, 95% CI, pp)

| Comparison | Estimate [95% CI] |
|---|---|
| single vs dense | +4.34 [+4.14, +4.55] |
| ens2 vs single | +0.37 [+0.14, +0.59] |
| ens2 vs dense | +4.71 [+4.53, +4.88] |
| ens2 gain over members | +1.43 [+1.27, +1.60] |
| ens4 vs single | -0.17 [-0.39, +0.05] |
| ens4 vs dense | +4.17 [+4.00, +4.34] |
| ens4 gain over members | +2.43 [+2.28, +2.59] |
| ens8 vs single | -1.94 [-2.13, -1.74] |
| ens8 vs dense | +2.40 [+2.28, +2.53] |
| ens8 gain over members | +3.36 [+3.28, +3.45] |


**Reading by the pre-registered rule:** A_4 and B_4 are both **shown**, so **H1 is supported**: the ensemble of 4 ternary CNNs beats the dense CNN by 4.17 pp [4.00, 4.34] and is not worse than the single wide ternary CNN by more than 0.5 pp (-0.17 pp [-0.39, +0.05], one-sided p 0.003, Holm 0.006). The other contrasts in the Holm family: A_2, B_2 and A_8 are shown; B_8 is not (the ensemble of 8 is 1.94 pp below the single wide ternary CNN).

### 3.2 Exploratory comparisons (uncorrected)
- Against the single wide ternary CNN the ensemble of 4 is equal (-0.17 pp, interval includes 0), the ensemble of 2 is slightly better (+0.37 pp [0.14, 0.59]) and the ensemble of 8 clearly worse; the pre-registered claim is non-inferiority, not superiority, and the superiority of the ensemble of 2 is exploratory.
- Ensembling gains over the mean member accuracy: +1.43 pp (N = 2), +2.43 (N = 4), +3.36 (N = 8); but the members get weaker as they get narrower (89.25%, 87.71%, 85.01% member accuracy against 90.31% for one wide ternary network), so the net effect peaks at N = 2.
- NLL is lowest for N = 2 (0.277, against 0.320 for one wide ternary CNN and 0.420 for the dense CNN) and higher for N = 8 (0.360).
- Bits including the full-precision parts (first convolution, classifier, batch norms and biases at 16 bits each, as reported in the table): dense 1.478 Mbit, single 1.601, N = 2 1.653, N = 4 1.767, N = 8 1.906. The ensemble of 4 therefore uses 19.6% more bits than the dense CNN and 10.4% more than the single wide ternary CNN when these parts are counted; the confirmatory contrasts follow the pre-registered counting of the inner layers only.
- Training time per seed: 34 s (dense), 187 s (single), 230 s (N = 2), 323 s (N = 4), 452 s (N = 8); the ensembles cost several times the compute of the dense CNN.
- The dense CNN at width 0.5 reached 85.97%, below my expectation of 87.5 to 88.5%; the A contrasts are large largely because of this weak baseline; the single wide ternary CNN, at 90.31%, matched the expectation of 89.5 to 90.3%.
- Tuning: for each arm the best validation accuracy exceeds the median by 0.8 to 2.0 pp (best 85.51 dense, 90.23 single, 88.81 N = 2, 87.02 N = 4, 84.37 N = 8 on the 5 000-image hold-out of single members).

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 8 final seeds vary the initialization, the order of the training batches and the augmentation draws of every member; the train/test split is the fixed CIFAR-10 split, so the intervals do not cover other splits or datasets. The tuning seeds vary the same things on the fixed hold-out of 5 000 training images.
- **Tuning.** Each arm has its own 8 independent tuning draws (random-search trials) with 2 tuning seeds, at the same length as its final run; with 8 trials the tuned optimum is noisy, a 5 000-image hold-out has a binomial standard error of about 0.4 pp, and the ensemble arms are tuned as single members (an ensemble of tuned members is not tuned as an ensemble).
- **Bit accounting.** The budget counts the ternary and dense weights of the five inner layers only; the full-precision first convolution and classifier of every member are reported but not counted, so the ensembles carry N copies of full-precision parameters; the smoke test measured them at 16 bits per parameter as about 4% of the budget for the dense CNN, 12% for the single wide ternary CNN, 17% for 2 members, 24% for 4 members and 33% for 8 members, which is large and works against the ensembles when counted (the confirmatory contrasts follow the E000083 counting; the realized totals including those parts are in the results table and an exploratory reading counts them). Ternary weights are assumed to be stored at the ideal log2 3 bits and the dense reference at 16 bits.
- **Compute.** The ensembles and the wide ternary network cost several times the training and inference compute of the dense network at equal bits; the experiment compares memory, not compute, and the seconds per seed are reported.
- **Scope.** One small CNN, one dataset, one training length, softmax averaging only; no claim about larger networks, other ensembling schemes (snapshot, distillation) or other quantization schemes.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The ensembles' members are tuned as single networks; the best validation accuracy of a single member of each narrow arm is much lower than the wide ternary one; the budget counts only the inner layers, so the full-precision parts of the members are additional; the dense baseline is weak; one dataset and one small CNN. The result is suggestive, not confirmed, and the ordering of N = 2, 4 and 8 depends on the bit counting.

### 3.5 Findings registered
- **F-205 (positive):** at equal counted bits an ensemble of 4 ternary CNNs reached 90.14% against 85.97% for the dense CNN (+4.17 pp) and was not worse than one wide ternary CNN (-0.17 pp, margin 0.5 pp); H1 supported; the full-precision parts add about 20% to the bits of the ensemble of 4 against the dense CNN.
- **F-206 (negative, exploratory):** the ensemble size matters: N = 2 reached 90.68% (+0.37 pp over the single wide ternary CNN, uncorrected), N = 4 equalled it, N = 8 lost 1.94 pp because each member is weak.

## 4. Paper draft

**Abstract.** Ensembles are a way to spend a bit budget on several small networks instead of one large one; for ternary-weight networks the comparison at equal total bits is not documented. On CIFAR-10 we compared, at the bit budget of a dense CNN of width 0.5 (16 bits per counted weight, ternary weights at log2 3 bits), the dense CNN, one wide ternary CNN and ensembles of 2, 4 and 8 narrower ternary CNNs, each arm tuned with independent random search and run on 8 seeds (exploratory, reduced protocol). The ensemble of 4 reached 90.14% against 85.97% for the dense CNN (+4.17 pp, 95% CI 4.00 to 4.34) and was not worse than the single wide ternary CNN (90.31%) by more than 0.5 pp (-0.17 pp, CI -0.39 to +0.05); the ensemble of 2 was slightly better than it (+0.37 pp) and the ensemble of 8 clearly worse (-1.94 pp). The budget leaves out the full-precision first and last layers of each member, which make the ensembles use up to 20% more bits in total. Scope is one small CNN and one dataset; the result is suggestive.

**Discussion.** Under the budget counted as in E000083, a few narrow ternary networks averaged together are about as good as one wide ternary network and far better than a dense network of the same bit count. The trade is not free: each member keeps a full-precision first convolution and classifier, which the ensemble of 4 pays four times (about 20% more bits than the dense CNN in total), and training and inference compute grow by several times. The ensemble of 8 shows the limit of the idea: members of width 0.56 are too weak (85.0%), and averaging recovers only part of the loss. The comparison with the dense CNN is made easy by a weak dense baseline at width 0.5.

**Conclusion.** In this reduced-protocol experiment an ensemble of 4 ternary CNNs at the counted bit budget of a dense CNN beat the dense CNN by 4.17 pp on CIFAR-10 and was not worse than one wide ternary CNN by more than 0.5 pp, so the pre-registered hypothesis is supported (suggestive, exploratory); it did not beat the single wide ternary CNN.

## 5. Relevance score

Both dates: 2026-12-27. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; ensembles and ternary networks are each known and the equal-bits comparison was not found, so 2.5; E: exploratory reduced protocol, capped at 2.5; the effects are large with narrow intervals and the hypothesis is confirmed, but one dataset, 8 seeds, and a budget that leaves out the full-precision parts, scored at the cap 2.5; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; the gain over the single wide ternary network is nil and the gain over the dense network comes from a weak baseline, scored 1.5; C: "active topic" = 3; low-bit networks and ensembles both returned papers, so 3.0). Hand computation: 0.25·2.5 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·3.0 = 0.625 + 0.625 + 0.450 + 0.125 + 0.225 + 0.300 = 2.350. ERS = **2.35** (N 2.5, E 2.5, R 3.0, T 1.25, A 1.5, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-27 searches (snippet level) found ensembles of binary or full-precision networks at a fixed memory (arXiv:2005.07292 for full precision, arXiv:1806.07550 for binary members) but no comparison of an ensemble of ternary networks with a dense and a wide ternary network at equal total bits; each ingredient is known, the combination was not found, so 2.5. |
| E evidence | 2.5 | Exploratory evidence, capped at 2.5: 8 seeds and 8 trials of 2 tuning seeds per arm (full protocol 10 and 12 of 3); the confirmed contrasts are large and the intervals narrow (A_4 +4.17 pp [4.00, 4.34], B_4 non-inferiority Holm p = 0.006), and H1 is confirmed, but only on one small CNN and one dataset, the counted-bits budget leaves out the full-precision parts and the dense baseline is weak. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit bdf92cae); one-command script; CIFAR-10 downloads from the standard source; 04:40:50 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.5 | A hint for memory-constrained deployment of ternary networks (a small ensemble matches one wide ternary network at the same counted bits), but the practical comparison against the single wide ternary CNN shows no gain, the full-precision parts and the compute cost grow with the number of members, and the evidence is one small CNN on CIFAR-10: a design hint, not a validated rule. |
| C timeliness | 3.0 | Low-bit networks and ensembles are active topics: the searches returned 2020 and 2018 papers on ensembles at a fixed memory and recent work on ternary and binary networks. |

Search queries: "ensemble of small ternary or binary weight networks versus single larger network at equal memory budget CIFAR-10"; "many small networks ensemble fixed memory budget accuracy versus one wide network, ensembles of quantized neural networks".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000050 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000051 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| **E000078 (this)** | 2.5 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.35 |

- WARN: R: sentence identical to E000050: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Deep Ensembles on a Fixed Memory Budget: One Wide Network or Several Thinner Ones? (arXiv:2005.07292).
2. Binary Ensemble Neural Network: More Bits per Network or More Networks per Bit? (arXiv:1806.07550).
3. E000083 (this repository), parent.
