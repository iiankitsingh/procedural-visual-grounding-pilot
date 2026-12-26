# Statistical reliability of paired visual-grounding evaluations

## Status and question
Retrospective audit of two already published, frozen synthetic visual-grounding experiments. Their aggregate results were known when this analysis was designed, so this is not a confirmatory preregistration. The specific calculations and new synthetic simulation design below are fixed before reading individual score rows or running the analyses. No model retraining, new inference, threshold selection, or claim about real images.

Source: Ankit Singh's procedural-visual-grounding-pilot, revision 940ec86a87d6d62644cc9a039166da8266ad8687. Inputs: factorial-extension/results/test_scores.csv and oracle-decomposition/results/scores.csv, original synthetic dataset CC BY 4.0; experiment results are explicitly not separately licensed under that notice. Use the user-owned public results as pinned read-only inputs, document exact hashes, do not redistribute raw results in the new package. A separate exploratory SigLIP paired-score reanalysis uses siglip-study/results/scores.csv; no model weights needed and no model inference.

Primary endpoint: bank minus canonical visible-target binary hit, paired by scene. Validate exactly 72 independently generated base layouts per seed, 18 refs × 4 bases × 16 conditions, with two methods and identical scene metadata. Require disjoint base and scene IDs across seeds. Verify original counts. Distinct scenes within a layout share latent geometry and perturbation draws; treat them as correlated observations.

Primary descriptive comparisons:
- Two seed-specific effects and equal-seed pooled effect (144 layouts, 2,304 matched scenes). Pair each scene before taking differences, aggregate each layout to its mean effect, and resample whole matched layouts within seed × ref strata (four layouts each) for 10,000 draws. Both original studies are known; no general-population inference or significance claims.
- Compare widths of ordinary paired scene-iid percentile bootstrap (incorrect independence assumption for this design) and stratified base-cluster percentile bootstrap, same fixed RNG seeds 2026122607 and 2026122608.
- Estimate seed B minus seed A with independently resampled strata. Describe rather than test equivalence. Report shape-specific pooled effects and leave-one-layout-out sensitivity.
- Report counts of wins, losses, ties, number of base layouts with positive/zero/negative mean changes. Distinguish paired differences from unpaired accuracy intervals.
- SigLIP study: only the two matched region-rankers, pair scene IDs and verify 120 scenes, 24 per condition. Report 2x2 discordance counts and condition-balanced paired bootstrap interval resampling within each of five conditions; descriptive secondary analysis on a different frozen design, not combined with factorial results.

New independent simulation, no real images:
- 2,000 replicate datasets per regime; 144 clusters × 16 observations. Within each cluster, paired difference takes {-1,0,+1} with marginal probabilities {.05,.75,.20}; mean improvement .15. Independent regime fixes probabilities; correlated regimes draw a per-cluster probability vector from Dirichlet(concentration × marginal probabilities), concentrations 50, 10, 2. Draw multinomial counts given each cluster's probabilities. These are stylized models, not fitted to the observed benchmark. Fixed seed 2026122609.
- For each dataset, compare normal 95% intervals using ordinary row-iid sample SE and layout-cluster sample SE (both 1.95996398454). Evaluate fraction covering true .15 and average width. Analytical design effect for this simulation is 1+(16-1)/(concentration+1); independent =1. Compare empirical mean SE ratios to analytical sqrt(design effect). Monte Carlo coverage error should be labelled as sqrt(p(1-p)/2000), not exact probability.
- No claim cluster intervals are universally valid or that this simulation represents natural images; synthetic assumptions and 144 independent cluster units explicit.

Freeze this protocol and analysis source before executing. All derived results, source hashes, tests and replay instructions will be saved privately pending owner publication approval.
