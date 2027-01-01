# Accuracy and validation

English | [日本語](https://takuizum.github.io/flexpydcm/ja/accuracy/)

How flexpydcm's results are checked, how closely they agree with R, and where the programs differ.

## How results are checked

flexpydcm is implemented from the equations of the papers, not translated from R code. What a result
is checked against depends on the feature:

- **Features that R offers** are compared numerically with the R packages (GDINA, CDM, variationalDCM
  and others named below). The reference values are computed once in R and stored in
  `tests/reference/`, and the test suite compares against them without R.
- **Features without a deterministic reference implementation** are checked by several other means:
  special cases that reduce to a feature already checked, an independent computation of the
  likelihood, vanishing gradients at the estimates, and the recovery of simulated parameters.
  These features are marked "no reference" in the table.

The scripts in `benchmarks/` compute the reference values and the comparisons.

| Feature | Compared with |
|---|---|
| G-DINA, DINA, DINO, ACDM, LLM, RRUM | R GDINA, CDM |
| Standard errors (`se="opg"`) | R GDINA |
| Sampling weights | R CDM (estimates), R survey with numDeriv (design-based standard errors), repeated rows |
| Monotone items | R GDINA |
| Fixed item parameters | R CDM, GDINA |
| Parameters equal across items | no reference (gradient, a duplicated item) |
| Parameter table | no reference (the same fits with `Model.fix`, `Model.equal_across_items` and priors) |
| SQUAREM, posterior modes, fixed mastery proportion | no reference (plain EM, direct implementation in NumPy) |
| Your own item models | no reference (subclasses that repeat the built-in models) |
| Sequential models | R GDINA |
| Polytomous attributes: pG-DINA, GDM | R GDINA, CDM |
| Polytomous attributes: hierarchies, multiple groups, monotone items | R GDINA |
| Polytomous attributes: item fit, DIF tests, tests of reduced item models | R GDINA |
| Polytomous attributes: `SPCDM`, `FAM`, GDM-PA | no reference (special cases, independent likelihood) |
| Tetrachoric structural models | R mvtnorm (class proportions and structural part) |
| Higher-order model of polytomous attributes | R mirt (structural part) |
| `BayesNet` | likelihood maximised directly in R |
| Covariates | R nnet, `glm` and `optim` (structural part); R poLCA (one whole model) |
| Multiple groups | R CDM, GDINA (EM); no reference for VB (separate fits, direct implementation in NumPy) |
| Forms with common items: estimated together, or with fixed items | R CDM, GDINA |
| Standard errors with an uncertain item bank | no reference (new fits at moved values, simulation) |
| Linking the ability of higher-order models, chains of links | R equateIRT, plink (Haebara, Stocking-Lord); minimum distance without a reference (direct minimisation, simulation) |
| Common ability of several groups | R mirt (structural part); the whole model without a reference (direct computation of the likelihood, simulation) |
| Distribution of the total score | no reference (enumeration of all response patterns, simulation) |
| Equipercentile equating of total scores | R equate (equating of given distributions) |
| Local equating of total scores | no reference (definition, exact arithmetic, simulation) |
| Screening of common items | no reference (one fit of both forms, simulation) |
| Mixture models | R CDM (saturated distribution) |
| Multilevel models | R glca (saturated distribution) |
| MC-DINA | R CDM (EM), R variationalDCM (VB) |
| MC-DINA: classification accuracy, `lr_test()`, `compare_fits()` | R CDM (accuracy: its estimator without the simulation part) |
| MC-DINA: `wald()`; MC-DINA and MC-rDINA: reliability; MC-rDINA: classification accuracy | no reference (independent calculation, simulation) |
| MC-rDINA | no reference (direct implementation in NumPy, MC-DINA estimates) |
| MC-SDT | the author's Julia code |
| Longitudinal models | R CDM as called by TDCM (EM), R variationalDCM (VB) |
| Restricted transitions | R CDM; likelihood maximised directly in R |
| Variational Bayes | R variationalDCM; with normal priors on the logit scale no reference (lower bound integrated numerically and maximised by a general optimiser, exact evidence of a tiny problem, EM and Gibbs sampling) |
| Gibbs sampling (experimental) | no reference (exact posterior of small problems, simulation-based calibration, EM and VB estimates; for the DINA model the draws of R dina); R posterior (R-hat, effective sample sizes) |
| M2, RMSEA2, SRMSR, item fit | R GDINA |
| TLI, CFI | R mirt (formulas and independence model) |
| Comparison of whole models: `compare_fits()` | R GDINA, CDM |
| Sequential models: item fit, person fit | no reference (binary special case, independent calculation, simulation) |
| Person fit | R CDM (appropriateness); `lz` only against its formula; `likelihood="conditional"` without a reference |
| Classification accuracy | R CDM, GDINA |
| Attribute reliability | R measr (given the posterior probabilities) |
| Discrimination indices | R GDINA, CDM |
| Bootstrap | R GDINA (within Monte Carlo error) |
| Plausible values | draws: no reference (posteriors computed separately); pooling: R mitools, mice |
| Item-level model tests, DIF | R GDINA, CDM |
| Purification of the anchors: `dif_screen()` | R GDINA (one data set, likelihood ratio tests); otherwise no reference (fits one by one, simulation) |
| DIF effect sizes | no reference (calculated by hand) |
| Tests of hypotheses: `wald()`, `lagrange()` | no reference (item-level tests, likelihood ratio tests, numerical derivatives) |
| Profile-likelihood intervals | no reference (independent likelihood, grid of fits) |
| Q-matrix validation, identifiability | R GDINA, cdmTools |
| Q-matrix estimation: `FactorLoading` | R cdmTools, psych, sirt |
| Number of attributes | R `eigen` (observed eigenvalues); otherwise no reference |
| Q-matrix estimation: `StochasticVB`, `PenalizedEM` | no reference (recovery of simulated Q-matrices, stationarity) |
| NPC, GNPC, MC-NPC, Q-matrix refinement | R NPCDTools |
| Classical item analysis | flexpyctt, which documents its own checks |

The figures of `flexpydcm.plotting` draw numbers from the result tables; tests read the drawn values
back and compare them with the tables. The points of the mesa plot are also compared with those of R
GDINA 2.13.2 `plot()` of a `Qval()` result on one simulated data set
(`benchmarks/compare_mesa_plot.py`).

## Comparison with R on the bundled data

Both bundled data sets were fitted with flexpydcm and with R GDINA 2.13.2 and CDM 8.3.14
(saturated attribute distribution, convergence criterion 1e-10), and the largest differences
were recorded ([`benchmarks/compare_datasets.py`](../benchmarks/compare_datasets.py); the R results are saved in
[`tests/reference/datasets.json`](../tests/reference/datasets.json), which [`tests/test_datasets.py`](../tests/test_datasets.py) checks against without R).

| Data / model | Log-likelihood | Parameters | Log-likelihood difference (GDINA) | Item success probabilities | Class proportions | Person mastery probabilities |
|---|---:|---:|---:|---:|---:|---:|
| ECPE / DINA | -42841.4909 | 63 | 1.5e-11 | 8.9e-12 | 8.3e-11 | 5.6e-10 |
| ECPE / DINO | -42920.3727 | 63 | 5.3e-10 | 7.4e-12 | 1.2e-10 | 8.3e-10 |
| ECPE / ACDM | -42745.4880 | 72 | 1.5e-11 | 5.7e-09 | 3.9e-09 | 4.2e-08 |
| ECPE / LLM | -42744.7574 | 72 | 2.9e-11 | 1.0e-08 | 5.0e-09 | 4.7e-08 |
| ECPE / RRUM | -42745.6425 | 72 | 7.3e-12 | 6.8e-09 | 5.7e-09 | 7.5e-08 |
| ECPE / G-DINA | -42738.5605 | 81 | 7.3e-12 | 3.0e-11 | 1.9e-12 | 7.8e-11 |
| Fraction subtraction / DINA | -4402.2997 | 295 | 2.7e-12 | 4.5e-11 | 1.6e-12 | 2.5e-10 |

The last three columns are the largest absolute differences from GDINA (over items x attribute
patterns, classes, and persons x attributes). The numbers of parameters match GDINA and CDM.
CDM's log-likelihood agrees within 3e-7 for DINA and DINO on ECPE and differs by up to 0.022 for
the other models, because CDM computes a different quantity in two ways:

- CDM is higher for G-DINA and the fraction DINA (by 7e-4 and 0.012). flexpydcm and GDINA keep the
  item success probabilities in `[1e-4, 1 - 1e-4]` and CDM does not, and these fits have estimates
  on that bound. With `EM(probability_bound=1e-12)` flexpydcm agrees with CDM within 5e-11.
- CDM is lower for ACDM, LLM and RRUM (by 0.019, 0.022 and 0.0014). Its default M-step for the
  ACDM and the LLM is weighted least squares on the link scale (`method = "WLS"`), not maximum
  likelihood. The fixed point of EM with that M-step reproduces CDM's value within 4e-6 (ACDM)
  and 2e-9 (LLM). For the RRUM, CDM maximises a likelihood with pseudo-counts added to the
  expected counts; reproducing that M-step gave CDM's value within 2e-6 (a one-off check that is
  not part of the tests). This reading of CDM comes from its source and these reproductions;
  CDM with `method = "ML"` has not been run.

[`tests/test_datasets.py`](../tests/test_datasets.py) checks the first two reproductions without R.

## Details by feature

### Estimation and item models

- [`benchmarks/compare_r.py`](../benchmarks/compare_r.py): EM log-likelihoods against R CDM (and GDINA)
- [`benchmarks/compare_datasets.py`](../benchmarks/compare_datasets.py): on the bundled ECPE and fraction subtraction data, the
  log-likelihood, number of parameters, item probabilities, class proportions and person
  mastery probabilities agree with R GDINA `GDINA()` ([`tests/test_datasets.py`](../tests/test_datasets.py); see
  [Comparison with R on the bundled data](#comparison-with-r-on-the-bundled-data))
- [`benchmarks/compare_additive_bound.py`](../benchmarks/compare_additive_bound.py): additive items (ACDM, LLM and
  RRUM) with estimates at `EM(probability_bound=...)`, on three data sets of 300 persons, against R
  GDINA `GDINA()`, which has the same bounds. The log-likelihood agrees within 2e-7 for the ACDM.
  For the LLM and the RRUM GDINA is lower by up to 0.014 and 0.004; its RRUM fits had not
  converged after 2000 iterations. Without a reference,
  [`tests/test_additive_bound.py`](../tests/test_additive_bound.py) checks that these estimates, and those of FAM and
  GDM items, satisfy the Karush-Kuhn-Tucker conditions of the maximum within the bounds (to 1e-6
  per person) and that the log-likelihood never decreases. Versions before the fix of issue #210
  could report convergence with a lower log-likelihood when an estimate of an additive item was
  at or close to a bound: the differences were between 0.01 and 51 in 30 A-CDM and LLM fits
  to data of 500 persons, mostly DINA data. Fits without estimates at a bound are unchanged
- [`benchmarks/compare_se.py`](../benchmarks/compare_se.py): the covariance of the item parameters with `se="opg"` agrees with
  R GDINA `vcov(fit, SE.type = 3)` ([`tests/test_se.py`](../tests/test_se.py)). Parameters on the probability boundary
  are differentiated as interior points, as in GDINA
- [`tests/test_unidentified.py`](../tests/test_unidentified.py): the parameters reported as not
  identified, without a reference. In a DINA model that cannot tell two classes apart, only the log-odds
  of these classes lose their standard errors, and those of the items are the same as in the model that
  merges the classes by an attribute hierarchy. The G-DINA and DINA models of the ECPE data, with a class
  proportion near 0, lose none
- [`benchmarks/compare_weights.py`](../benchmarks/compare_weights.py): fits with sampling weights
  (`fit(..., weights=...)`) agree with R CDM `gdina(weights =)` for DINA and G-DINA, one population and
  two groups: the log-likelihood to 6e-12, the item probabilities to 1e-9 and the class proportions to
  2e-8. CDM has no design-based standard errors. For the DINA model the covariance of the item
  parameters with `se="sandwich"` agrees to a relative 1e-5 with R survey `svytotal()` of the influence
  values, which come from numerical derivatives (numDeriv) of the likelihood written in R; survey's
  factor $n / (n - 1)$ is divided out ([`tests/test_weights.py`](../tests/test_weights.py)). The same
  tests check that integer weights give the estimates, log-likelihood, AIC, BIC and the `"hessian"` and
  `"opg"` covariances of data with repeated rows, also with missing responses, additive, monotone,
  sequential and MC-DINA items, fixed parameters, structural models, freed items, priors, a fixed
  mastery proportion, SQUAREM and several starts; for a mixture model without the covariance
- [`benchmarks/compare_monotone.py`](../benchmarks/compare_monotone.py): monotone items against R GDINA `mono.constraint = TRUE`
  (ECPE with G-DINA; simulated data with G-DINA items of up to 4 attributes, some left free;
  DINA with two reversed items). The log-likelihood agrees to 5e-11 and 5e-8, and the item and
  class probabilities to 3e-7 ([`tests/test_monotone.py`](../tests/test_monotone.py)). With the reversed items GDINA's
  optimizer leaves masters 5e-7 below non-masters and stops at its iteration limit, 5e-4 above
  flexpydcm's log-likelihood, which keeps the order exactly. The constrained likelihood can
  have several local maxima; on noisy data the two programs, starting from different values,
  can stop at different ones
- [`benchmarks/compare_constraints.py`](../benchmarks/compare_constraints.py): fixed parameters agree with R CDM `gdina(delta.fixed =)`
  (a whole item fixed) and GDINA `GDINA(model = "UDF")` (interactions fixed at 0) in the
  log-likelihood (3e-10), the number of parameters and the item and class probabilities
  ([`tests/test_constraints.py`](../tests/test_constraints.py)). For parameters equal across items CDM's `delta.designmatrix`
  counts the same parameters but stops far below the maximum likelihood, so those fits are
  checked by the gradient of the marginal log-likelihood at the estimate and by a duplicated
  item, whose equal parameters reproduce the unconstrained fit
- [`benchmarks/compare_sequential.py`](../benchmarks/compare_sequential.py): the sequential DINA, G-DINA and A-CDM (and G-DINA with
  5% missing responses) on GDINA's `sim21seqDINA` data against R GDINA `GDINA(sequential =
  TRUE)`: the log-likelihood agrees to 6e-11, the category probabilities to 3e-8, the class
  proportions to 7e-9, the mastery probabilities to 1.4e-7 and the OPG standard errors to a
  relative 5e-10 ([`tests/test_sequential.py`](../tests/test_sequential.py))
- [`tests/test_squarem.py`](../tests/test_squarem.py): the SQUAREM acceleration (the default of `EM`), which R GDINA and CDM do
  not offer, checked without a reference: it reaches the maximum of plain EM run to
  `tol=1e-9` (ECPE with G-DINA, constrained and additive items, a log-linear structural
  model, an attribute hierarchy and multiple groups), its log-likelihood never decreases, and for
  G-DINA its accepted points have the log-likelihoods of the same algorithm written in NumPy (to
  1e-8, after the same numbers of EM steps, with accepted and with rejected extrapolations)
- [`tests/test_em_options.py`](../tests/test_em_options.py): the posterior modes (`EM(item_prior=..., class_prior=...)`) and the
  fixed mastery proportion (`EM(fixed_mastery=...)`), which no R package fits, checked without a
  reference against an EM written in NumPy from the M-step formulas: the estimates are a fixed
  point of it to 1e-8 with the same log-likelihood. Flat priors, and a mastery proportion fixed at
  its estimate, give back the maximum likelihood. With SQUAREM the fits reach the same
  estimates, the log posterior never decreases and the mastery proportion stays fixed
- [`tests/test_parameter_table.py`](../tests/test_parameter_table.py): fits with an edited parameter table (`fit(..., table=...)`)
  take as many iterations and give the same estimates as `Model.fix`, `Model.equal_across_items`
  and `EM(item_prior=...)`, and a table with the estimates of a converged fit stops within 2
  iterations

### Distribution of the attributes

- [`benchmarks/compare_tetrachoric.py`](../benchmarks/compare_tetrachoric.py): tetrachoric structural models against R mvtnorm. No DCM
  package fits them by maximum likelihood (CDM's `gdina(HOGDINA = 1)` estimates the one-factor
  model from pairwise tetrachoric correlations and a least-squares factor analysis). The class
  proportions for 2 to 5 attributes (correlations up to 0.99) agree with `pmvnorm(algorithm =
  Miwa())` to 3e-10, except one 5-attribute case where Miwa's grid differs by 9e-6 from
  Genz-Bretz with `abseps = 1e-12`, which flexpydcm matches to 9e-9. Given class counts, the
  structural estimates agree with `optim` on Miwa's probabilities to 1e-7 (unstructured with 3
  and 4 attributes, one factor with free and equal loadings, and the posterior counts of a
  whole EM fit) ([`tests/test_tetrachoric.py`](../tests/test_tetrachoric.py))
- [`benchmarks/compare_polytomous_higher_order.py`](../benchmarks/compare_polytomous_higher_order.py): the higher-order model of polytomous
  attributes. No DCM package is a reference: R GDINA's `att.dist = "higher.order"` treats the
  levels as binary (its pattern probabilities do not sum to one above level 1) and CDM has no
  polytomous higher-order model. Given class counts, the structural M-step is the generalised
  partial credit model (the 2PL for binary attributes) of the attribute patterns weighted by
  the counts, which R mirt fits on the same quadrature grid (`survey.weights`,
  `theta_lim = c(-6, 6)`). With free, equal and fixed slopes on 3 attributes with 3, 2 and 4
  levels, and with the posterior class counts of a whole EM fit to 6000 simulated persons,
  the structural log-likelihood agrees to 1e-10 and the intercepts and slopes to 3e-6
  ([`tests/test_polytomous_higher_order.py`](../tests/test_polytomous_higher_order.py), which also checks the class proportions against a
  direct computation to 1e-13 and the recovery of simulated parameters)
- [`benchmarks/compare_bayes_net.py`](../benchmarks/compare_bayes_net.py): `BayesNet` against a direct maximum of the marginal
  likelihood in R. No R package fits it by maximum likelihood (CDM's `reduced.skillspace` fits
  log-linear coefficients by weighted least squares), so R writes the likelihood of a DINA model
  with the network from the edges and maximises it with `optim` (BFGS, analytic gradient). On a
  chain, a v-structure, a network with a hard hierarchy and a 4-attribute tree, the
  log-likelihood agrees to 1e-10, the item and conditional probabilities to 1e-7 and the
  standard errors (inverse numerical Hessian, delta method) to 4e-9. The model with no edges
  reproduces `Independent` and a complete DAG `Saturated` (with or without a hierarchy)
  ([`tests/test_bayes_net.py`](../tests/test_bayes_net.py))
- [`benchmarks/compare_covariates.py`](../benchmarks/compare_covariates.py): covariates in the structural model. No R package
  estimates a DCM with covariates by a deterministic method (CDM `gdm()` / `gdina()` and GDINA
  handle groups only), so the structural part is compared with R on its own: with the posterior
  class probabilities held fixed, the M-step is a multinomial logit with fractional responses,
  and its estimates and standard errors agree with `nnet::multinom` (`Saturated`; 1.3e-7, the
  tolerance of its optimiser) and with a Poisson `glm` with one intercept per person
  (`Independent`, `LogLinear(2)`; 1e-9) ([`tests/test_covariates.py`](../tests/test_covariates.py)).
  [`benchmarks/compare_covariates_polca.py`](../benchmarks/compare_covariates_polca.py) compares a whole model in the one case that another
  implementation covers: G-DINA items (identity link) that require every attribute make the
  unrestricted latent class model, and with `Saturated` and covariates it agrees with R poLCA
  1.6.0.2 `poLCA(cbind(...) ~ x1 + x2, nclass = 4)` started from flexpydcm's estimates
  (log-likelihood within 1e-8, item probabilities 2.3e-7, coefficients 6.9e-7, `se="opg"`
  standard errors a relative 1.3e-7). Models with restricted items (DINA, ...) and the
  log-linear forms with covariates are not compared with another implementation as a whole;
  they are checked by reductions: with the constant only it gives
  the model without covariates (log-likelihood, item parameters and their standard errors),
  with a group indicator the two-group model of `with_groups` (`Saturated` and `Independent`:
  log-likelihood, posteriors, class proportions per group, and for `Independent` the
  coefficients and their standard errors from the multiple-group covariance by the delta
  method); the score of the marginal likelihood is 0 at the estimates, and simulated logistic
  regressions are recovered
- [`benchmarks/compare_covariates.py`](../benchmarks/compare_covariates.py) also checks the structural M-step of the higher-order
  latent regression (`HigherOrder` with covariates, slopes free and fixed) against R `optim`
  (BFGS) and `optimHess` on the same objective, with the integral over the ability computed
  independently by a trapezoid rule of 801 points (flexpydcm: 41 points): estimates agree to
  5e-8 and standard errors to 7e-7. The whole higher-order model with covariates is not
  compared with another implementation; it is checked by reductions (with the constant only
  it is `HigherOrder`; a shift of the ability is a shift of the intercepts, the reduction of a
  group indicator), by the score being 0 at the estimates and by the recovery of a simulated
  latent regression

### Groups, mixtures and clusters

- [`benchmarks/compare_multigroup.py`](../benchmarks/compare_multigroup.py): for two-group DINA and G-DINA, with all items shared, two
  items group-specific and all items group-specific, the log-likelihood, number of parameters,
  item probabilities and class proportions per group agree with R CDM
  `gdina(group =, invariance =)` (and, for all items shared, GDINA `GDINA(group =)`)
  ([`tests/test_multigroup.py`](../tests/test_multigroup.py))
- [`benchmarks/compare_linking.py`](../benchmarks/compare_linking.py): two forms with 5 common items and different populations, DINA
  and G-DINA. Estimated together, with the items of the other form missing, the log-likelihood, number
  of parameters, item probabilities and class proportions agree to 1e-7 with R CDM `gdina(group =)` and
  GDINA `GDINA(group =)`; with the common items fixed by `fix_common_items()` they agree with CDM
  `gdina(delta.fixed =)` ([`tests/test_linking.py`](../tests/test_linking.py))
- `propagate_bank_uncertainty()` has no reference implementation. It follows the two-step estimation of
  Gong and Samaniego (1981). The change of the estimates with the fixed values agrees with that of new
  fits at moved values, also along a chain of three forms, and after adding the information that the new
  form has about the common items the standard errors agree to 5% with those of one fit of both forms
  ([`tests/test_bank_uncertainty.py`](../tests/test_bank_uncertainty.py))
- In 300 simulated chains of three forms of 12 items, 6 of them common, with 500 persons in the bank
  and 2000 per new form ([`benchmarks/simulate_bank_uncertainty.py`](../benchmarks/simulate_bank_uncertainty.py)),
  the 95% intervals of the second form contain the log-odds of the classes in 82% (G-DINA) and 89% (DINA)
  of the samples when the bank is taken as known, and in 96% and 95% with
  `propagate_bank_uncertainty()`; for the item parameters 93% and 94%, and 95% and 96%. In the third form
  the corrected rates are 94 to 97%, and with 2000 persons in the bank (G-DINA) 94 to 95%
- `screen_common_items()` has no reference implementation in R. Its statistics follow from the reported
  estimates and covariances, and it flags the same item as the Wald tests within one fit of both forms.
  In 200 simulated pairs of samples per condition, with 500 or 2000 persons per form, the DINA and
  G-DINA models and different populations, the 5% tests reject 4.8 to 5.6% of the items without drift, and
  the mean difference of their estimates is within the simulation error of 0. A guessing probability
  that rises from 0.2 to 0.35 is found in 68 to 76% of the samples of 500 persons and in all samples
  of 2000 ([`benchmarks/simulate_common_item_screening.py`](../benchmarks/simulate_common_item_screening.py))
- [`benchmarks/compare_ability_linking.py`](../benchmarks/compare_ability_linking.py): `link_abilities()`
  with `method="haebara"` and `"stocking_lord"` agrees with R equateIRT 2.5.2 `direc()`, given the
  intercepts, slopes and covariance matrices of the attributes as those of common items: the constants
  and their standard errors to 1e-7. The minimum distance method has no reference implementation; it
  agrees with a direct minimisation over the parameters of the attributes and the constants, and its
  standard errors with numerical derivatives ([`tests/test_ability_linking.py`](../tests/test_ability_linking.py))
- Precision of the linked ability by the number of attributes, for a population N(0.5, 0.8²) and four
  items per attribute ([`benchmarks/simulate_ability_linking.py`](../benchmarks/simulate_ability_linking.py), 300
  samples per condition). With free slopes and minimum distance the standard deviation of `A` is 0.16,
  0.11 and 0.06 with 3, 4 and 6 attributes and 1000 persons per form, and 0.07, 0.06 and 0.04 with 3000;
  that of `B` is 0.11, 0.10 and 0.07, and 0.06, 0.05 and 0.04. The 95% intervals contain `A` in 91% of
  the samples with 3 attributes and 1000 persons, and `A` and `B` in 93 to 96% in the other conditions.
  The 5% test of invariance rejects 2 to 5%. With 3 attributes and 1000 persons a slope can diverge, and
  `method="haebara"` then sometimes gives a useless `A` (above 10); the other two methods do not
- `link_abilities()` with polytomous attributes, whose adjacent-category logits are those of the generalised
  partial credit model, agrees with R plink 1.5-1 to the 6 decimals that plink reports
  ([`benchmarks/compare_polytomous_ability_linking.py`](../benchmarks/compare_polytomous_ability_linking.py)):
  the constants of `"haebara"` for attributes with 3 and 4 levels, and those of `"stocking_lord"` also with
  a binary attribute among them (plink weights the curves of binary items differently for Haebara). plink
  has no standard errors and no minimum distance method; these agree with numerical derivatives and a
  direct minimisation ([`tests/test_polytomous_ability_linking.py`](../tests/test_polytomous_ability_linking.py)).
  In 300 simulated samples per condition
  ([`benchmarks/simulate_polytomous_ability_linking.py`](../benchmarks/simulate_polytomous_ability_linking.py)),
  with free slopes and minimum distance, the standard deviation of `A` and of `B` is 0.07 with three
  attributes of 3 levels and 1000 persons per form and 0.04 with 3000; the 95% intervals contain `A` and
  `B` in 95 to 98% of the samples, also with four attributes of 2 to 4 levels, and the 5% test of invariance
  rejects 3 to 5%
- `Model.with_common_ability` has no reference implementation as a whole. Its structural part agrees with
  R mirt 1.48 `multipleGroup()`, given the expected class counts of the fitted groups as weighted response
  patterns ([`benchmarks/compare_common_ability.py`](../benchmarks/compare_common_ability.py)): for three
  groups with free, equal and fixed slopes and for attributes of 3 levels, the log-likelihood to 2e-7 and
  the intercepts, slopes, means and standard deviations to 2e-5. R GDINA (`anchor = "all"`) estimates
  the ability distribution of the other groups as free weights on the quadrature points instead of a
  normal distribution, and R CDM has separate slopes in every group. The whole model agrees with a direct
  computation of the likelihood and its numerical derivatives, with the latent regression on group
  indicators (`with_covariates`, fixed slopes), and with itself after a change of the reference group
  ([`tests/test_common_ability.py`](../tests/test_common_ability.py)). In 300 simulated samples per
  condition ([`benchmarks/simulate_common_ability.py`](../benchmarks/simulate_common_ability.py)), with an
  ability N(0.5, 0.8²) in the second group and four items per attribute, the 95% intervals contain the
  mean and the standard deviation in 93 to 97% of the samples, for 4 attributes with 500, 1000 and 3000
  persons per group and for 6 attributes with 1000. The 5% likelihood ratio test against separate
  abilities rejects 3 to 6%. The precision is about that of `link_abilities()`; with free slopes, 4
  attributes and 500 persons per group the standard deviation of the estimated mean is 0.108 instead of
  0.115, and with 1000 persons a slope of a separate fit diverged in 1 of the 300 samples, which made the
  link useless (`A` = 22), but not the common ability
- `chain_ability_links()` agrees with R equateIRT 2.5.2 `chainec()` for a chain of three forms with
  `method="haebara"` and `"stocking_lord"`: the constants, their standard errors and their covariance to
  4e-7 ([`benchmarks/compare_ability_linking.py`](../benchmarks/compare_ability_linking.py)). Minimum
  distance has no reference implementation; for it and for longer chains, groups of one fit and mirrored
  abilities the results agree with exact transformations, numerical derivatives and a closed form
  ([`tests/test_ability_chain.py`](../tests/test_ability_chain.py)). In 300 simulated chains of three
  forms with 5 attributes each, 4 of them shared with the next form
  ([`benchmarks/simulate_ability_chain.py`](../benchmarks/simulate_ability_chain.py)), the 95% intervals
  contain `A` and `B` of the first form and the growth from the first to the second form in 92 to 96% of
  the samples with 1000 or 3000 persons per form and minimum distance. Without the covariance between the
  links the standard errors would be 13 to 25% too large
- `score_distribution()` is compared with the sum over all response patterns of 6 items (binary, and
  sequential with up to 3 steps; one and two groups), to a relative error of 1e-12, and with the
  frequencies of the total scores of 20,000 simulated persons who were not used in the fit
  ([`tests/test_score_distribution.py`](../tests/test_score_distribution.py))
- [`benchmarks/compare_equating.py`](../benchmarks/compare_equating.py): the equated scores of
  `equate_observed_scores()` agree to 1e-8 with R equate 2.0.9 `equate(type = "equipercentile")`, given
  the same two distributions, for forms of 12 and 15 items in the new, the old and a synthetic
  population. How the distributions follow from the model has no reference; it is checked with
  `score_distribution()` ([`tests/test_equating.py`](../tests/test_equating.py))
- `method="local"` has no reference implementation. Its formula and the two ways to choose the
  transformation of a person are those of van der Linden (2002, Eqs. 18 to 20,
  [ERIC ED473530](https://eric.ed.gov/?id=ED473530)), with the latent class in place of the ability. The
  report assumes continuous distributions; the even spread of every score is a choice of flexpydcm. It
  gives no example that can be recomputed. Xin and Zhang (2015) define the same transformations for
  attribute patterns (Eq. 7), choose that of the estimated pattern (Eq. 8) without naming the estimator,
  and do not say how the discrete scores are made continuous. A form equates to itself, and the results agree with
  exact rational arithmetic, also for probabilities below 1e-30
  ([`tests/test_equating.py`](../tests/test_equating.py))
- In a simulation with forms of 15 items and different populations
  ([`benchmarks/simulate_equating.py`](../benchmarks/simulate_equating.py)), the bias of the local
  transformations is at most 0.03 score points with 500 persons per form and rounds to 0.00 with 2000,
  against up to 0.10 for one transformation for everybody. The class of a person must be estimated too:
  with 2000 persons the bias of the equated scores of the persons is up to 0.03 by the estimated class
  and 0.04 by the posterior mean, whose root mean squared error is slightly smaller in three of
  the four classes. As in van der Linden's simulations, both are less biased than one transformation for everybody
- The conclusions of the simulation study of Xin and Zhang (2015), not its numbers, which the paper only
  shows in figures. [`benchmarks/simulate_local_equating.py`](../benchmarks/simulate_local_equating.py)
  takes their conditions (6 attributes, 36 DINA items, no common items), but a Q-matrix of its own with
  the same numbers of items that require one, two and three attributes, new item parameters in each of 50
  replications and the MAP estimate of the pattern. The mean absolute bias given the true pattern and
  the score is 0.05 score points with local equating and 0.17 with one transformation for everybody
  (equivalent groups, 10,000 persons per form), and 0.05 against 0.15 and 0.17 with populations of
  different ability. It grows as the sample shrinks (0.12 against 0.19 with 1000 persons) and with 5% and
  10% of the answers reversed at random (0.09 against 0.19 and 0.15 against 0.22). Local equating is not
  better in every pattern: its bias is smaller in 91% of them with 10,000 persons and in 71% with 1000
- [`benchmarks/compare_mixture.py`](../benchmarks/compare_mixture.py): two-component mixtures against R CDM's `gdina` on the DCM
  with the component as one more attribute (saturated distribution; a G-DINA item freed across
  the components requires that attribute too, a freed DINA item has the design `1, Z, eta,
  eta*Z` through `Mj`, `method = "ML"`). Started from flexpydcm's estimates, CDM stays at them:
  log-likelihood within 1e-11, class and mixing proportions 1e-10, item probabilities 2e-5
  (EM stops early along flat directions), same number of parameters. From its default start
  CDM reaches the same maximum for the DINA mixture and a lower one (by 4.9) for the G-DINA
  mixture. The all-free G-DINA mixture also reproduces flexpydcm's own fit with the extra
  attribute ([`tests/test_mixture.py`](../tests/test_mixture.py)). Mixtures with other structural models are checked by
  the stationarity of their M-step and simulation only
- [`benchmarks/compare_multilevel.py`](../benchmarks/compare_multilevel.py): multilevel models against R glca 1.4.2's nonparametric
  multilevel latent class model (`glca(..., group =, nclass =, ncluster =)`, Vermunt, 2003). A
  G-DINA model whose items all require all K attributes is the unrestricted latent class model
  with 2^K classes, so the two agree up to labels: one attribute with 2 cluster classes and two
  attributes with 3 (unequal cluster sizes). From glca's default starts and from flexpydcm's
  estimates: log-likelihood, BIC, cluster class proportions, class proportions and item
  probabilities within 1e-10, same number of parameters. [`tests/test_multilevel.py`](../tests/test_multilevel.py) also checks
  restricted items and `HigherOrder` within the classes, which glca cannot fit, by a
  brute-force log-likelihood, the stationarity of the EM estimate, the single-level fit with one
  person per cluster, and simulation. Standard errors are not compared

### Polytomous attributes

- [`benchmarks/compare_polytomous.py`](../benchmarks/compare_polytomous.py): polytomous attributes on simulated data. pG-DINA (the
  G-DINA and DINA models; 2 attributes with 3 levels, and 3 attributes with 3, 2 and 4 levels
  and 5% missing responses) against R GDINA `GDINA`: the log-likelihood agrees to 5e-11, the
  item probabilities to 7e-9, the class proportions to 2e-9 and the posterior level
  probabilities to 2e-8. The GDM (2 and 3 attributes with 3 levels, data from the GDM)
  against R CDM `gdm(irtmodel = "2PL", skillspace = "full")`: the likelihood has several
  local maxima, and CDM's EM (without starting values) stops 5.6 and 0.4 below flexpydcm's
  maximum, where the gradient is below 1e-6; flexpydcm's likelihood at CDM's estimates is
  CDM's to 3e-11, and CDM with the slopes fixed at flexpydcm's estimates reaches its
  log-likelihood, intercepts and class proportions to 3e-7 ([`tests/test_polytomous.py`](../tests/test_polytomous.py)). On
  data from pG-DINA the default start stops 11 below CDM; with 20 starts (`EM(n_starts=20)`)
  flexpydcm reaches a maximum 6.4 above CDM, the one that EM started at CDM's estimates also
  reaches. With 50 starts (`--multi-start`) the 2-attribute case keeps the default start's
  maximum, and the 3-attribute case reaches one 0.10 higher (several maxima within 0.2, with
  near-empty classes). GDM on binary attributes reproduces the LLM
- [`tests/test_spcdm.py`](../tests/test_spcdm.py): the sp-CDM, which R does not offer, checked without a reference
  implementation (the data of the paper's example are not public). On binary attributes it
  reproduces the G-DINA model (log-likelihood to 1e-8, estimates and standard errors to 1e-6).
  On simulated data (2 attributes with 3 levels, 18 items, 3000 persons) the three links and
  the G-DINA model over the dummy attributes `1{A >= m}` with a linear
  hierarchy (the same model, through the code of attribute hierarchies) reach the same
  maximum to 1e-6 with the same number of parameters; the log-likelihood recomputed from the
  reported parameters by the paper's Eq. 1 over all classes agrees to 1e-6, the gradient at
  the estimate is below 1e-4, and the pG-DINA (a special case) stays below. With 20000
  persons the item probabilities come back within 0.05 and the class proportions within 0.02
- [`tests/test_fam.py`](../tests/test_fam.py): the main-effects special cases of the sp-CDM (`FAM`), which R does not
  offer, checked without a reference implementation. On binary attributes every variant
  reproduces the ACDM, LLM and RRUM (log-likelihood to 1e-8). On simulated data (2 attributes
  with 3 levels, 18 items, 3000 persons, data from each variant) the identity and logit
  variants reach the maximum of the additive model over the dummy attributes `1{A >= m}` they
  use with a linear hierarchy to 1e-6, with the same number of parameters; the log-likelihoods
  are ordered pA-CDM (the ACDM on polytomous attributes) <= max- / min-fA-M <= fA-M <= sp-CDM;
  and the log-likelihood recomputed from the reported parameters over all classes agrees to
  1e-6. Where an estimate is at a probability bound, the dummy route can stop lower, since it
  also keeps the probabilities of the forbidden dummy patterns within the bounds. The
  min-fA-M has `sum(M - q) + 1` parameters, one fewer per attribute than the paper's count;
  the docstring of `FAM` gives the reading
- [`tests/test_gdm_pa.py`](../tests/test_gdm_pa.py): the GDM-PA (`GDM(required_level="maximum")`), checked without a
  reference implementation (R CDM's `gdm` multiplies the levels by the Q-matrix entries
  instead of capping them). With every required level at the highest level it reproduces the
  GDM (log-likelihood to 1e-8), and with every required level 1 the LLM of the indicators
  `1{A >= 1}` and the max-fA-M with the logit link (1e-6). On simulated data (2 attributes
  with 4 levels, 18 items, 4000 persons) it stays below the max-fA-M with the logit link, the
  log-likelihood recomputed from the reported parameters over all classes agrees to 1e-6,
  and the gradient at the estimate is below 1e-4
- [`benchmarks/compare_polytomous_hierarchy.py`](../benchmarks/compare_polytomous_hierarchy.py): attribute hierarchies among
  polytomous attributes. R GDINA has hierarchies of binary attributes only, so the pG-DINA is
  compared with the same model on the dummy attributes `1{A >= m}`: GDINA `GDINA(att.str = )`
  with a linear hierarchy among the dummies of an attribute and the prerequisites between
  attributes. On simulated data (2 attributes with 3 levels, G-DINA and DINA; 3 attributes with
  3, 2 and 4 levels and 5% missing responses) the numbers of parameters are the same, the
  log-likelihood agrees to 6e-11, the item
  probabilities of the permitted patterns to 7e-11 and the class proportions to 4e-11. The
  sp-CDM, which R does not offer, is checked without a reference implementation: it reaches the
  maximum of flexpydcm's G-DINA on the dummy attributes to 1e-6 with the same number of
  parameters. For the pG-DINA, sp-CDM, fA-M and GDM the log-likelihood recomputed from the
  reported tables by enumerating the permitted classes agrees to 1e-6. With two levels the
  results are those of the binary hierarchy, and with 20000 persons the item probabilities
  come back within 0.05 and the class proportions within 0.02
  ([`tests/test_polytomous_hierarchy.py`](../tests/test_polytomous_hierarchy.py))
- [`benchmarks/compare_polytomous_groups.py`](../benchmarks/compare_polytomous_groups.py): multiple groups and monotone items
  with polytomous attributes against R GDINA `GDINA(group = )` and `GDINA(mono.constraint = TRUE)`
  on simulated data. Two and three groups (G-DINA and DINA; up to 3 attributes with 3, 2 and 4
  levels and 5% missing responses): the numbers of parameters are the same, the log-likelihood
  agrees to 2e-9, the item probabilities to 5e-10 and the class proportions to 4e-10. Monotone
  G-DINA items where the constraint is active, in one and two groups: 3e-9, 2e-8 and 5e-9. The
  monotone sp-CDM, which R does not offer, is compared with GDINA's monotone G-DINA on the
  dummy attributes `1{A >= m}` with a linear hierarchy, the same model: 8e-8, 5e-8 and 2e-9
  (GDINA keeps the order only to 1e-9). The isotonic regression on the order of the levels is
  also checked against a general constrained optimizer, and freeing every item gives one fit
  per group ([`tests/test_polytomous_groups.py`](../tests/test_polytomous_groups.py))
- [`benchmarks/compare_polytomous_diagnostics.py`](../benchmarks/compare_polytomous_diagnostics.py): item fit and DIF tests with
  polytomous attributes (2 attributes with 3 levels, two groups of 1500 persons, two items with
  DIF) against R GDINA, for the pG-DINA (G-DINA and DINA) and for the sp-CDM as GDINA's G-DINA on
  the dummy attributes. `itemfit()`: the observed proportions, correlations and log odds ratios
  agree to 1e-12, and the expected values and z within GDINA's simulation error (largest
  difference in z 0.09). Likelihood ratios of the DIF tests against the deviances of
  `GDINA(group = )` with the item group-specific: 2e-10, with the same degrees of freedom. Wald
  tests of the pG-DINA against `dif(method = "wald", SE.type = 3)`, without the covariance
  between groups as in GDINA: a relative 2e-7. GDINA has no Wald reference for the sp-CDM here.
  For the fA-M and GDM the Wald and likelihood ratio tests are only compared with each other
  ([`tests/test_polytomous_diagnostics.py`](../tests/test_polytomous_diagnostics.py))
- [`benchmarks/compare_polytomous_item_model_tests.py`](../benchmarks/compare_polytomous_item_model_tests.py): tests of reduced item
  models with polytomous attributes against R GDINA, on simulated data of 3000 persons. pG-DINA
  (3 attributes with 3, 3 and 2 levels), in one group and in two groups with shared items: the
  Wald statistics agree with `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` to a
  relative 1e-6 and the likelihood ratios with the deviances of `GDINA()` refits to 2e-10. The
  sp-CDM (2 attributes with 3 levels), which R does not offer, is compared with GDINA's G-DINA on
  the dummy attributes: the likelihood ratios against the pG-DINA and the fA-M with the three links
  agree to 2e-10 (GDINA stops with an error in one of the 40 refits), and the Wald statistics
  computed in R from GDINA's estimates and covariance to a relative 2e-6; GDINA's `modelcomp()`
  does not take these models. The degrees of freedom are the same throughout. The other special
  cases (`GDM`, the max- and min-fA-M) are checked by their degrees of freedom only, and hierarchies
  and items free across groups by comparing the Wald and likelihood ratio tests
  ([`tests/test_polytomous_item_model_tests.py`](../tests/test_polytomous_item_model_tests.py))

### Multiple-choice models

- [`benchmarks/compare_mcdina.py`](../benchmarks/compare_mcdina.py): MC-DINA against R CDM `mcdina` (saturated attribute
  distribution) on CDM's `data.cdm01`, the same data with 5% missing responses, and simulated
  data with options sharing a q-vector: the log-likelihood agrees to 8e-8, the option
  probabilities to 4e-10, the class proportions to 2e-10 and the mastery probabilities to
  6e-9. With items that have no uncoded option, CDM's EM stops at a maximum 2300 below
  flexpydcm's; both form the same groups, and flexpydcm's likelihood at CDM's estimates is
  CDM's to 5e-11 ([`tests/test_mcdina.py`](../tests/test_mcdina.py)). The delta-method standard errors are checked by
  two-option items, which reproduce the DINA fit and its standard errors
- [`tests/test_mc_rdina.py`](../tests/test_mc_rdina.py): VB for the MC-rDINA model. No other package fits this model, so it
  is checked without a reference implementation: every iteration and the bound equal a direct
  NumPy implementation written per latent class from the model's definition (1e-9, with free
  and mixed free and "equal" items, also with missing responses and other priors); the bound
  never decreases, and at the fixed point its gradient with respect to the variational
  parameters vanishes (automatic differentiation, below 1e-6); with free effects and weak
  priors (sd 30) the option probabilities and class proportions are within 0.0065 of the
  MC-DINA EM estimates (simulated data, 6000 persons, 10 items), and the key-first and
  presentation orders give option probabilities within 0.002 of each other; with "equal"
  effects the ratios of the distractor probabilities do not depend on the class (1e-12), and
  the masters' option probabilities are the softmax of DeCarlo's utilities with the
  estimated `d` and the intercepts taken from the non-masters (1e-10); simulated parameters
  are recovered (20000 persons, correlation above 0.99), and the attribute patterns are
  classified about as well as with the true parameters
- [`tests/test_mc_sdt.py`](../tests/test_mc_sdt.py): VB for the MC-SDT model. The converged fits of both variants equal
  the author's Julia implementation (`StickBreakingVB` and `CollapsedStickBreakingVB` with
  exact updates; simulated data, 400 persons, 10 items of 3 to 5 options): `d` within 2e-4
  and the bound within 4e-8 for the mean field (the Julia fit stops on the relative change
  of the bound), and `b`, `d` and `lambda` within 1e-6 for the collapsed variant
  ([`benchmarks/compare_mc_sdt_julia.py`](../benchmarks/compare_mc_sdt_julia.py) writes the reference, so the test runs without
  Julia). Every update and the bound equal a direct NumPy implementation written per person
  and item (1e-9, also with missing responses and other priors); the mean-field bound never
  decreases and its gradient vanishes at the fixed point, and the collapsed fixed point
  solves its update equations (1e-10); the option probabilities are DeCarlo's softmax with
  the estimated `d` (1e-10); and simulated `d` and `lambda` are recovered up to the bias of
  the variational approximation (correlation above 0.6 and 0.75, the collapsed variant less
  biased than the mean field one)

### Longitudinal models

- [`benchmarks/compare_longitudinal.py`](../benchmarks/compare_longitudinal.py): two time points against R CDM `gdina` called as R
  TDCM `tdcm()` does (the transition DCM), with tighter convergence. Without measurement
  invariance (simulated data) the log-likelihood agrees to 3e-6, the item probabilities to
  1.2e-5, the joint class proportions to 9e-7 and the mastery probabilities to 4e-5 (CDM
  stops a little early). On TDCM's `data.tdcm01` CDM stops at a local maximum 0.88 below
  flexpydcm's (the same likelihood; CDM's estimates are an EM fixed point). With invariance
  CDM's `delta.designmatrix` fit stops below the maximum and reports a log-likelihood that
  does not match its estimates; there flexpydcm's maximum is higher and its gradient vanishes.
  Three time points are checked by the likelihood of all paths of patterns and by the
  gradient at the estimate; two time points without invariance reproduce the G-DINA model
  over 2K attributes, standard errors included, and with monotone items the monotone G-DINA
  model over 2K attributes ([`tests/test_longitudinal.py`](../tests/test_longitudinal.py))
- [`benchmarks/compare_transitions.py`](../benchmarks/compare_transitions.py): restricted transitions. No forgetting (two time points,
  G-DINA per time point; A1 or both attributes) against R CDM `gdina` with TDCM's skill space
  without the forgotten patterns (as `tdcm(..., forget.att =)` builds it): started from
  flexpydcm's estimates CDM stays there (log-likelihood 2e-11, joint class proportions 2e-11,
  item probabilities 2e-5 as EM stops early along flat directions; same number of parameters);
  from its own start it stops 6e-6 below. Independent and homogeneous transitions (three time
  points, DINA; five combinations with and without forgetting) against the likelihood written
  out in R (forward algorithm) and maximised by `optim` from flexpydcm's estimates and from a
  fixed start: log-likelihood within 1e-10, item, initial, transition, learning and forgetting
  probabilities within 6e-8, and their standard errors (delta method from `optimHess`) within
  2e-8. With one attribute independent transitions reproduce the unrestricted fit, and with two
  time points homogeneous transitions do ([`tests/test_transitions.py`](../tests/test_transitions.py))

### Variational Bayes

- [`benchmarks/compare_variationaldcm.py`](../benchmarks/compare_variationaldcm.py): variational Bayes against R variationalDCM. The
  reference values saved with `--write-reference` are used by [`tests/test_variationaldcm.py`](../tests/test_variationaldcm.py)
  (the tests do not need R)
- [`benchmarks/compare_vb_mcdina.py`](../benchmarks/compare_vb_mcdina.py): VB for the MC-DINA model against R variationalDCM
  `mc_dina` (simulated data, 500 persons, 12 items with 2 to 4 options). variationalDCM
  re-estimates its priors in every iteration, starts at random and reports a bound with the
  sign of two prior terms reversed, so two converged fits cannot be compared; single
  iterations are, exactly. From variationalDCM's state after 2 and after 40 iterations, one
  flexpydcm update gives the expected counts of its next iteration (6e-13), and flexpydcm's
  bound equals the one it reports once the sign is corrected (6e-12)
  ([`tests/test_variationaldcm_mcdina.py`](../tests/test_variationaldcm_mcdina.py)). The items are such that both packages form the
  same groups: variationalDCM puts every pattern that equals no coded q-vector in the group
  of the uncoded option, and does not model items without an uncoded option, or options
  sharing a q-vector, as one multinomial distribution per group. Without R,
  [`tests/test_vb_mcdina.py`](../tests/test_vb_mcdina.py) checks that every iteration and the bound equal a direct NumPy
  implementation with Dirichlet posteriors on the option probabilities (1e-8, also with
  missing responses and other priors), that items with two options give the DINA model's VB
  fit, that the bound increases monotonically, and that simulated option probabilities are
  recovered
- [`benchmarks/compare_vb_hmdcm.py`](../benchmarks/compare_vb_hmdcm.py): VB for longitudinal models against R variationalDCM
  `hm_dcm` (simulated data, 400 persons, 8 items per time point, item parameters per time
  point, variationalDCM's default priors given to flexpydcm's kernel). variationalDCM has one
  transition matrix for all time points, so the models are the same for two time points
  only. Two time points (saturated and DINA items): at variationalDCM's solution,
  flexpydcm's forward-backward pass gives its class memberships (6e-15) and expected
  transitions (2e-13), the bound equals the one it reports (5e-12), and one flexpydcm update
  moves the parameters by at most 1e-5 (variationalDCM's convergence); flexpydcm reaches the
  same bound. Three time points: the class memberships, expected transitions and the bound
  agree in the same way at its solution; the update of the transition parameters differs by
  design (flexpydcm's expected transitions summed over the pairs of time points are
  variationalDCM's). Reference values for [`tests/test_variationaldcm_hmdcm.py`](../tests/test_variationaldcm_hmdcm.py).
  Measurement invariance and missing time points have no R reference; without R,
  [`tests/test_vb_longitudinal.py`](../tests/test_vb_longitudinal.py) checks that every iteration and the bound equal a direct
  NumPy implementation of the forward and backward recursions on the probability scale
  (1e-8; three time points with missing responses, with and without measurement
  invariance), that the bound is below the exact log evidence of a tiny problem (all paths
  enumerated), that it increases monotonically, that the fit tends to the cross-sectional
  VB fit when the second time point is unobserved and the transition prior is made strong,
  and that simulated parameters are recovered

- [`tests/test_vb_multigroup.py`](../tests/test_vb_multigroup.py): VB for multiple-group models. No other package fits this
  model, so it is not compared with R. With every item free across groups the fit equals the
  separate fits of the groups (bound 1e-7, posterior parameters relative 1e-6, also with missing
  responses). With shared and free items, one iteration and the bound equal a direct NumPy
  implementation (relative 1e-9), which gives those of a single population for one group; the
  converged fit is a fixed point of its update. The bound never decreases and is below the exact
  log evidence of a tiny problem (all memberships enumerated), and simulated class proportions and
  item probabilities are recovered

- [`tests/test_vb_logit.py`](../tests/test_vb_logit.py): VB with normal priors on the logit scale, for the
  LLM and for the log-linear CDM (`logit_prior="normal"`). It is not compared with R: variationalDCM
  has Beta priors only, and the R code that supplements Wang, Zhang & Lu (2025), for the saturated model
  with other priors, was not used. For 60 persons and 4 items with missing responses and informative priors, the
  lower bound equals its definition with the Pólya-Gamma variables integrated numerically (1e-5), and
  a general optimiser (BFGS over the means, covariances and Dirichlet parameters, from another
  start) finds the same maximum (1e-5) and the same posteriors (0.005). The bound never decreases and is
  below the exact log evidence of a tiny problem (all memberships enumerated, the coefficients
  integrated by quadrature). With 20000 persons and 16 items the means are within 0.06 of a standard
  error of the EM estimates and the success probabilities within 0.012 of the true ones
- [`benchmarks/compare_vb_llm.py`](../benchmarks/compare_vb_llm.py): the same models against `fit_gibbs()`
  with the same priors (3 attributes, 24 items, guessing and slip 0.1 or 0.2, 5 data sets each of 500
  (LLM only), 1000 and 4000 persons; largest R-hat 1.005). The means of the item parameters are within 0.13
  posterior standard deviations of those of Gibbs sampling, and the persons' mastery probabilities differ
  by 0.006 or less on average (root mean square). The standard deviations are too small, and do not
  improve with more persons: the median ratio to Gibbs sampling is 0.68 to 0.75 for items that require
  one attribute, 0.77 to 0.81 for two and 0.75 to 0.86 for three (0.58 at the lowest), and for the class
  proportions 0.97 to 0.98 with guessing and slip 0.1 and 0.80 to 0.82 with 0.2. The central 95% intervals of the item
  parameters contain the true value in 82% to 90% of the cases, those of Gibbs sampling in 94% to 96%

### Gibbs sampling

- [`tests/test_experimental_gibbs.py`](../tests/test_experimental_gibbs.py): `fit_gibbs()`, without
  a reference implementation of the sampler. In a problem of 6 persons and 3 items (missing
  responses, uniform and informative priors, an attribute hierarchy, a G-DINA item with and without
  the monotonicity constraint, the LLM with and without it, the log-linear CDM with it) the posterior means
  of the item parameters, for DINA and DINO also of the class proportions, are within 5 Monte Carlo
  standard errors of the exact ones, computed by enumerating every assignment of the persons to the
  classes (the integrals over the coefficients on the logit scale are averages over draws from the
  prior, for which the tolerance is 0.01 wider). In simulated data the posterior means are within
  0.25 (DINA and DINO, 3000 persons), 0.35 (unconstrained G-DINA, 5000 persons) and 0.45 (LLM, 2000
  persons; the monotone LLM, which EM does not fit, against the EM estimates of the unconstrained LLM,
  far from the constraint) of a standard error of the EM estimates, and the posterior standard
  deviations within 12%, 15% and 20% of the EM standard errors. The means are within 0.003 (DINA and DINO) and a
  quarter of a standard error (G-DINA) of those of VB. When every item requires one attribute, the
  monotone G-DINA model has the posterior of the DINA model. The sums of 1, 2, 7
  and 300 Pólya-Gamma variables have the theoretical mean, variance and Laplace transform
- [`tests/test_experimental_gibbs_mc.py`](../tests/test_experimental_gibbs_mc.py): `fit_gibbs()` for
  the MC-DINA model. In a problem of 6 persons and 3 items the posterior means of the option
  probabilities and class proportions are within 5 Monte Carlo standard errors of the exact ones, by
  enumeration. In simulated data (3000 persons, 5% missing) they are within 0.4 posterior standard
  deviations of the EM estimates and of the posterior means of VB, and the standard deviations within
  15% of the EM standard errors. Items with two options and one required attribute have the
  posterior of the G-DINA sampler
- [`benchmarks/simulate_gibbs_sbc.py`](../benchmarks/simulate_gibbs_sbc.py): simulation-based
  calibration (Talts et al., 2018) with parameters drawn from the priors, 100 persons, 6 items and
  2 attributes for DINA and DINO, 3 otherwise. The rank of the true value among 99 draws should be
  uniform. With `p_k` the p-value of a chi-square test of the ranks of parameter `k` (20 bins), the
  statistic is Fisher's, `T = -2 Σ log p_k`. The parameters are dependent, so `T` does not have the
  chi-square distribution that Fisher's method assumes. Its null distribution comes from 1000
  replicates in which a random one of the 100 values of every data set, the truth and its draws,
  takes the place of the truth: `p = (1 + #{T_b ≥ T}) / 1001`, at least 0.001. In 300 sets of
  independent draws from an exact posterior this test rejects 1.3%, 5.0% and 10.7% at the levels 1%,
  5% and 10%, and the chi-square distribution 2.7%, 7.0% and 11.7%
- In every model the ranks include that of the marginal log-likelihood, a function of all parameters
  and the responses (Modrak et al., 2023): without it the test misses a sampler that uses a part of
  the data only. For the models before MC-SDT we added it afterwards and repeated all runs with the
  same seeds; the p-values below are the new ones. All 16 deliberate errors in the higher-order,
  MC-rDINA and longitudinal models still give p = 0.001. For the log-likelihood alone, in the runs
  whose ranks do not depend on mixing, Fisher's method gives p = 0.39 (12 higher-order runs) and 0.64
  (6 of MC-rDINA), but 0.0055 for the 15 longitudinal runs, four of which are below 0.05 (0.002,
  0.019, 0.020 and 0.036). The recorded log-likelihoods equal a separate forward recursion (1e-12). We
  then ran 30 more (seeds 3 to 8 for each of the five kinds of transitions), having decided beforehand
  to take a combined p below 0.05 as an error of the sampler. They give 0.23, with one below 0.05, so
  we take the first result for chance. The p-values of all parameters together in the 30 runs combine
  to 0.42
- Results of this test for two seeds each: p = 0.66 and 0.30 (DINA), 0.35 and 0.92 (DINO) and 0.80 and
  0.39 (monotone G-DINA) from 300 data sets, and 0.90 and 0.73 (monotone log-linear CDM), 0.40 and
  0.22 (LLM with a prior of positive effects) and 0.78 and 0.93 (monotone LLM) from 200 data sets. The
  monotone LLM gives 0.001 when the sampler ignores the constraint or lets the effects fall to -0.2
- The Gibbs samplers of the LLM, the log-linear CDM, the MC-rDINA and the MC-SDT model draw the
  Pólya-Gamma variables in two ways. `polya_gamma="approximate"`, the default, draws their sum over the
  persons of a class at once: 32 terms of its series and a gamma variate for the rest, with an error of
  the skewness below 1e-7 for logits up to 10. In samples of 400,000 it is not told apart from sums of
  exact draws (Kolmogorov-Smirnov tests for 1, 3 and 20 variables and four logits, smallest of 12
  p-values 0.025). `polya_gamma="exact"` draws one variable per response without approximation. Both agree
  with the exact posteriors of small problems of all these models, and in data of 1000 (MC-SDT: 300)
  persons their posterior means of the LLM, the MC-rDINA and the MC-SDT model differ by less than one
  Monte Carlo standard error of the difference. With 1000 persons, 15 items, 4 chains and 1300 sweeps on 6
  cores the LLM took 7 seconds with the default and 66 with the exact draws, the MC-rDINA model 10 and
  128, and the MC-SDT model with 300 persons 12 and 50
- The p-values of the calibration of these models are, unless noted, those of the default. The exact
  draws were the only ones when we first ran it. After we added the default we repeated only
  one of these runs (LLM, first seed; the same p-value), because `polya_gamma="exact"` gives the same draws bit for bit as that version (10 settings of these
  models). Their p-values, for the same seeds: 0.87 and 0.45 (monotone log-linear CDM), 0.54 and 0.37
  (LLM), 0.60 and 0.64 (monotone LLM), 0.40, 0.52 and 0.70 (MC-rDINA, free effects), 0.95, 0.29 and 0.53
  (equal effects), 0.94, 0.35 and 0.50 (MC-SDT with `d > 0`), and 0.099, 0.72 and 0.61 (without). The
  deliberate errors named for these models, and the posterior means of `d` of the MC-SDT model compared
  with the true values below, are also of the exact draws. With the default, Pólya-Gamma variables drawn
  at a logit of 0, or 15% too many of them, give 0.001 in the log-linear CDM, MC-rDINA and MC-SDT models
- MC-DINA in the same benchmark (5 items of 2 to 4 options, 2 attributes, 300 data sets each). With 5
  persons and the usual starting values p = 0.92 and 0.94. With 100 persons p = 0.41 and 0.75 when the
  chain passes through the true values (Besag & Clifford, 1989), but p = 0.001 for both seeds from the
  usual starting values, and with 15 persons p = 0.007, 0.66 and 0.57. The cause is the modes with
  other labels of the classes, between which the chains do not travel. `relabel=True` only adds moves
  between them; with it the usual starting values give p = 0.48, 0.49 and 0.014 with 100 persons, and
  0.26 with 15. The third seed is still low; with 40 instead of 10 sweeps per kept draw and 3000
  instead of 1000 warm-up sweeps it gives 0.31. A fourth seed with 1000 data sets gives 0.61, and 0.24
  with the longer chains
- The G-DINA model without the monotonicity constraint (6 items, 3 attributes, 100 persons) in the
  same benchmark: p = 0.001 (one seed) from the usual starting values, p = 0.67 and 0.69 with
  `relabel=True`
- [`benchmarks/enumerate_gibbs_modes.py`](../benchmarks/enumerate_gibbs_modes.py): every mode of an
  MC-DINA posterior by enumeration (30 persons with 3 response patterns, 23 million tables of persons per
  pattern and class). Three modes hold 0.902, 0.050 and 0.048 of the mass; they put the persons of a
  pattern in one class and differ only in the labels. Of 200 chains from the usual starting values 72%
  stay in one mode for 2000 sweeps, and the first mode gets 0.55 of the draws. Some of these chains stay
  in modes with a mass below 0.0002. With `relabel=True` no chain stays in one mode, and the shares of
  the draws are 0.902, 0.050 and 0.048
- [`tests/test_experimental_gibbs_relabel.py`](../tests/test_experimental_gibbs_relabel.py):
  `relabel=True` keeps the posterior means of small MC-DINA and unconstrained G-DINA problems (2 and
  3 attributes, a hierarchy) within 5 Monte Carlo standard errors of the exact ones, visits the modes
  above in proportion to their mass (0.03), and leaves the estimates of a large MC-DINA sample,
  whose labels the data determine, within 0.4 posterior standard deviations of those of EM
- [`tests/test_experimental_gibbs_longitudinal.py`](../tests/test_experimental_gibbs_longitudinal.py):
  `fit_gibbs()` for longitudinal models. In problems of 2 to 4 persons and 3 items (2 and 4 time
  points, missed time points, item parameters shared or free over time, DINA and G-DINA, uniform and
  other Dirichlet priors) the posterior means of all item parameters, initial and transition
  probabilities are within 5 Monte Carlo standard errors of the exact ones, computed by enumerating
  every path of every person. The drawn paths have the enumerated joint distribution. In simulated
  data (DINA, 2000 persons, 3 time points, 5% missing) the guessing and slip means are within 0.35
  posterior standard deviations of the EM and VB estimates, the standard deviations of guessing within
  15% of the EM standard errors, and the initial and transition probabilities within 0.6 posterior standard
  deviations and 0.02 of VB with the same priors. The LLM and the monotone G-DINA model agree with EM
  within 0.5 posterior standard deviations (2 time points)
- Restricted transitions in the same tests (`no_forgetting` for one attribute, for all with
  `homogeneous`, `homogeneous`, `transitions="independent"`, and all three): the posterior means are
  within 5 Monte Carlo standard errors of the exact ones, by enumeration of the paths. In simulated data
  (DINA, 3000 persons, 3 time points) the item parameters are within 0.5 posterior standard deviations
  of the EM estimates, with standard deviations within 20% of the EM standard errors, and the initial and
  transition probabilities within 0.8 posterior standard deviations and 0.03. VB does not support
  restricted transitions, so there is no comparison with it
- The longitudinal DINA model in the calibration benchmark (100 persons, 6 items, 2 attributes, 3 time
  points, 1000 data sets each). The truth has a random position in a chain that runs from it in both
  directions of time, so that the ranks are uniform however slowly the chain mixes. For three seeds
  each p = 0.87, 0.20 and 0.22 (unrestricted), 0.11, 0.78 and 0.61 (`no_forgetting`), 0.050, 0.79 and
  0.43 (`homogeneous`), 0.23, 0.45 and 0.014 (`independent`) and 0.59, 0.49 and 0.89 (all three). The
  15 p-values are themselves compatible with a uniform distribution (Fisher's method, p = 0.20). Six
  deliberate errors all give p = 0.001 with 300 data sets: a backward step without the transition
  matrix, a prior concentration that is off by 0.5, homogeneous transitions counted from the first two
  time points only, forbidden moves removed after the draw, attributes exchanged, and a Beta prior
  that is off by 0.5
- The same from the usual starting values (`--start fit`). Unrestricted, p = 0.16, 0.80 and 0.038 from
  300 data sets, and 0.62 and 0.86 from 1000. The third seed is still low; longer chains (40 instead
  of 10 sweeps per kept draw, 3000 instead of 300 warm-up sweeps) give 0.11. Restricted, with 1000
  data sets and two seeds, p = 0.12 and 0.051 (`no_forgetting`), 0.11 and 0.24 (`homogeneous`), 0.008
  and 0.71 (`independent`) and 0.84 and 0.036 (all three). Longer chains give 0.88, 0.96 and 0.38 for
  the lowest three (0.051, 0.008 and 0.036), and 0.14 to 0.92 for the four restrictions with two new
  seeds. Slow mixing explains a part of the low values: the kept draws of the shorter chains have a
  median autocorrelation of 0.34 (`independent`; 0.08 in the longer ones), with which the test rejects
  about 9% at the level 5%. The rest we take for chance, as the test above does not depend on mixing
- [`tests/test_experimental_gibbs_higher_order.py`](../tests/test_experimental_gibbs_higher_order.py):
  `fit_gibbs()` with `HigherOrder` (free, equal and fixed slopes). In problems of 5 and 6 persons and 3
  or 4 DINA items the posterior means of the intercepts, slopes, class proportions, guessing and slip
  are within 5 Monte Carlo standard errors (plus 0.001) of the exact ones, by enumeration of the classes
  of all persons and quasi-Monte Carlo integration over the priors. In simulated data (3000 persons;
  DINA, monotone G-DINA, LLM and MC-DINA) the intercepts and slopes are within 0.5 posterior standard
  deviations of the EM estimates, with standard deviations within 25% of the EM standard errors. The
  class proportions given the parameters are those of EM (1e-12). The steps for the intercepts and
  slopes keep the joint distribution of the parameters and the classes: in 600,000 draws from it no mean
  of up to 42 statistics changes by more than 2.3 standard errors
- The DINA model with the higher-order distribution in the calibration benchmark (100 persons, 6
  items, 3 attributes, 1000 data sets each, `--thin 3`, chains in both directions of time): p = 0.42,
  0.031, 0.27, 0.43 and 0.50 with free slopes, 0.010, 0.22, 0.42, 0.89 and 0.31 with a common slope,
  and 0.72 and 0.41 with fixed slopes. As 0.031 and 0.010 were among the first six (0.019 and 0.007
  without the log-likelihood), we ran the check of the steps above and six more seeds, chosen before
  their results were known, which show nothing; we take the two for chance. The 12 p-values together
  give 0.095 (Fisher's method). Five deliberate errors all give p = 0.001: no Jacobian in the move of
  a slope, or only once for a common slope, no prior of the intercepts in that move, a wrong scale of
  the prior of the slopes, and the prior of the intercepts counted twice
- [`tests/test_experimental_gibbs_mc_rdina.py`](../tests/test_experimental_gibbs_mc_rdina.py):
  `fit_gibbs()` for the MC-rDINA model, which no other package fits. In problems of 5 persons, 3 items
  and 2 attributes (free effects, an equal effect for one item, options in the order of presentation)
  the posterior means of the utilities, option probabilities and class proportions are within 5 Monte
  Carlo standard errors (plus 0.001) of the exact ones, by enumeration of the classes of all persons and
  quasi-Monte Carlo integration over the priors. Items with two options give the exact posterior of the
  LLM. The step for the utilities keeps the joint distribution of the utilities and the responses
  (40,000 draws from it, within 4 standard errors). In simulated data (3000 persons, 8 items, priors
  N(0, 10²)) the option probabilities are within 0.4 posterior standard deviations of the EM estimates
  of the equivalent MC-DINA model, with standard deviations within 15% of its standard errors, and the
  utilities are within 0.4 standard deviations of the VB means. The two orders of the options agree
  within 0.3 standard deviations under these wide priors; under the default N(0, 2²) they differed by up
  to 0.5 standard deviations (0.007 on the probability scale), as the same prior of the utilities is
  then another prior of the probabilities
- The MC-rDINA model in the calibration benchmark (100 persons, 6 items with 2 to 4 options, 2
  attributes, 1000 data sets each, `--thin 3`, chains in both directions of time): p = 0.45, 0.90 and
  0.84 with free effects and 0.74, 0.83 and 0.34 with equal effects (seeds 0 to 2). Five deliberate
  errors all give p = 0.001 (300 data sets, free effects): no offsets of the branches, the Pólya-Gamma
  variables drawn at a logit of 0, branches after the chosen option counted as reached, the prior
  counted twice, and the utilities drawn without their correlation
- [`tests/test_experimental_gibbs_mc_sdt.py`](../tests/test_experimental_gibbs_mc_sdt.py):
  `fit_mc_sdt_gibbs()` for the MC-SDT model, not compared with another package. In two problems of 4
  persons and 3 items (one missing response; with and without the constraint on `d`, two sets of priors)
  the posterior means of `b`, `d`, the option probabilities and `lambda` are within 5 Monte Carlo
  standard errors (plus 0.001) of the exact ones, by enumeration of all knowledge states and quasi-Monte
  Carlo integration over the priors; the probabilities of knowing an answer are within 0.01. The
  marginal log-likelihood and the moments of `lambda` given the item parameters equal enumeration and
  Gauss-Jacobi quadrature (1e-12 and 1e-10). The step for `b` and `d` keeps the joint distribution of
  the parameters, the knowledge states and the responses (40,000 draws from it, within 4 standard
  errors). In simulated data (1000 persons, 12 items, 5% missing) the errors of `b` and `d` are on
  average below 0.5 posterior standard deviations, with a root mean square of 0.7 to 1.3 standard
  deviations (0.9 to 1.1 for `lambda`)
- The MC-SDT model in the calibration benchmark (100 persons, 6 items with 2 to 4 options, 1000 data
  sets each, `--thin 3`, chains in both directions of time): p = 0.78, 0.58 and 0.23 with `d > 0` and
  0.85, 0.80 and 0.45 without the constraint (seeds 0 to 2). The ranks include that of the
  log-likelihood. We added it after a first round without it (p = 0.079 to 0.91 for the same six runs),
  because that round did not detect a sampler that ignores `lambda` when it draws the knowledge states
  (p = 1.00): this one draws every item from its posterior given the responses to that item alone, which
  is calibrated for every single parameter. With the log-likelihood it gives p = 0.91 with 300 data
  sets, where only the log-likelihood is conspicuous (0.006), and 0.003 with 1000 data sets and a new
  seed (log-likelihood below 0.001). Five other deliberate errors give p = 0.001 (300 data sets, 1000
  for the last one): no offsets of the branches, the Pólya-Gamma variables drawn at a logit of 0, the
  prior counted twice, no Beta weights in the draw of `lambda`, and the absolute value of an
  unconstrained `d` instead of a truncated draw. The test of the exact posterior rejects all six
- [`benchmarks/simulate_mc_sdt_bias.py`](../benchmarks/simulate_mc_sdt_bias.py) `--gibbs`: posterior
  means of `d` in the data of the bias table in [features](features.md#mc-sdt-model) (1500 persons,
  `lambda` from Beta(2, 2), 5 data sets each, two chains). With the default prior Beta(1, 1) they are
  0.63, 0.57 and 0.58 too small on average for 8, 15 and 30 items, 2.0 to 2.5 posterior standard
  deviations (root mean square). With the prior Beta(2, 2) the mean errors are -0.06, 0.04 and 0.01, and
  the root mean squares 0.97, 1.09 and 0.94 standard deviations. So the bias comes from the prior of
  `lambda` and not from the sampler. The chains are short (500 warm-up sweeps and 500 draws) and mix
  slowly, with R-hat up to 1.54. With 2000 of each, the prior Beta(2, 2) gives -0.05 for 8 and 0.02 for
  15 items, with R-hat up to 1.12
- [`tests/test_experimental_gibbs_q.py`](../tests/test_experimental_gibbs_q.py):
  `estimate_q_matrix_gibbs()`, not compared with another implementation (the R package edina, for the
  DINA model of Chen, Culpepper, Chen & Douglas, 2018, exists). In five problems of 3 to 6 persons with 5
  items and 2 attributes or 7 items and 3 attributes (DINA and DINO, both permitted sets, one missing
  response, five sets of priors) the posterior means of guessing, slip, the number of attributes per item
  and the proportions of the classes with none and all attributes are within 5 Monte Carlo standard
  errors (plus 0.001) of the exact ones, and the posterior probability of every Q-matrix up to the order
  of the attributes within 0.01, by enumeration of all permitted Q-matrices and all classes of all
  persons. The permitted sets agree with `check_identifiability()` and with the definition of the paper,
  and the DINO likelihood with that of the DINA model for the reversed responses (1e-12). In simulated
  data (1000 persons, 20 items, 4 attributes, 3% missing) the true Q-matrix is recovered for DINA and DINO
- The DINA model with an unknown Q-matrix in the calibration benchmark (100 persons, 7 items, 3
  attributes, the true Q-matrix uniform on the permitted set, 1000 data sets each, `--thin 3`, chains in
  both directions of time; ranks of quantities that do not depend on the order of the attributes, with the
  log-likelihood): p = 0.71, 0.83 and 0.73 with `constraint="strict"` and 0.91, 0.77 and 0.65 with
  `"two_identities"` (seeds 0 to 2). Six deliberate errors all give p = 0.001 (300 data sets, `"strict"`):
  no constraint on the Q-matrix, classes not drawn again after the Q-matrix, no truncation to `guessing <
  1 - slip`, exchanges always accepted, the responses to the item counted twice in the draw of its row,
  and rows drawn without the other items. The test of the exact posterior rejects all six too. It did not
  reject the last two until we added a problem whose data determine the Q-matrix better
- [`benchmarks/compare_q_samplers.py`](../benchmarks/compare_q_samplers.py): chains of the DINA model
  from random starting values (18 items, 4 attributes, uniform classes, guessing = slip = 0.2, the
  permitted set of the paper), and how many have the true Q-matrix as the one drawn most often in their
  second half. The other two samplers draw the Q-matrix given the classes, as we read the paper: every
  entry in turn, or 8 entries of a column by a Metropolis step. They give the exact posterior of a small
  problem (0.002), so they are right but slower to mix. One data set gives two chains. The numbers are of
  few chains, and not a replication of the paper, whose chains are longer (30,000 sweeps) and whose
  guessing and slip values we do not know

  | Sampler | Sweeps | 500 persons | 4000 persons |
  |---|---:|---:|---:|
  | Classes summed out (used here) | 1000 | 20 of 20 | 9 of 10 |
  | Every entry given the classes | 1000 | 17 of 20 | 4 of 10 |
  | Every entry given the classes | 10,000 | 9 of 10 | 4 of 10 |
  | Columns given the classes | 1000 | 0 of 20 | 0 of 10 |
  | Columns given the classes | 10,000 | 4 of 10 | 1 of 10 |

  A sweep of the first sampler takes about five times as long with 4000 persons (22 instead of 4.5 ms on
  one core). It can also stay at a wrong Q-matrix, as one chain did; the next item has the frequency
- [`benchmarks/simulate_q_recovery.py`](../benchmarks/simulate_q_recovery.py): how often
  `estimate_q_matrix_gibbs()` (4 chains with random starting values, 1000 warm-up sweeps and 1000 draws)
  and `StochasticVB` (default settings) return the true Q-matrix up to the order of the attributes, in the
  design of Chen et al. (2018): DINA, 18 items, 4 attributes with the correlation `rho` before they are cut
  at 0, 50 data sets per condition, the same for all methods. Guessing and slip are 0.2, as we do not know
  the values of the paper, so its rates are not reproduced

  | Persons | `rho` | Gibbs, `"strict"` | Gibbs, `"two_identities"` | `StochasticVB` |
  |---:|---:|---:|---:|---:|
  | 500 | 0 | 47 of 50 | 47 of 50 | 48 of 50 |
  | 500 | 0.15 | 50 of 50 | 50 of 50 | 50 of 50 |
  | 4000 | 0 | 50 of 50 | 50 of 50 | 50 of 50 |
  | 4000 | 0.15 | 50 of 50 | 50 of 50 | 50 of 50 |

  Both Gibbs settings miss the same three data sets, in one entry of 72, and `StochasticVB` misses two of
  them. The sampler is not the cause: chains that start at the true Q-matrix do not return it either. The
  Gibbs sampler took about 18 seconds per data set with 500 and 180 to 260 with 4000 persons on one core,
  `StochasticVB` 12 to 15
- The same runs show how often a chain stays at a wrong Q-matrix. With 4000 persons, 15 of 800 chains
  (2%) did, never two in one run, so the estimate of the four chains was still right. With 500 persons
  none did. It is more frequent in the design of the recovery test (1000 persons, 20 items, unequal
  classes, 24 data sets with 8 chains each): 19 of 192 chains for DINA and 19 of 192 for DINO after 1000
  sweeps, and 29 of the 96 groups of four chains had at least one. More sweeps hardly help: 20 and 20
  chains after 400 sweeps. Every run whose chains disagreed had an R-hat above 1.05, and the marginal
  log-likelihood of a chain that stayed was lower than that of the others by more than 150. In one of the
  24 DINO data sets the posterior mode is another Q-matrix that fits as well as the true one
- [`tests/test_experimental_gibbs_general_q.py`](../tests/test_experimental_gibbs_general_q.py):
  `estimate_general_q_matrix_gibbs()`, not compared with another implementation. In three problems of 3 and 4
  persons with 5 and 6 items and 2 attributes (two sets of priors, one missing response) the posterior means
  of the inclusion probability and of the success probability of every class, and the probability of every
  pattern of active effects of every item, are within 5 Monte Carlo standard errors (plus 0.0005) of the exact
  ones, by summation over all classes of all persons and all patterns and quadrature over the coefficients.
  The bound that keeps the items monotone and the permitted patterns agree with their definitions
- The same model in the calibration benchmark (`--model general-q`: 100 persons, the default priors
  restricted to monotone items and permitted patterns, 1000 data sets each, `--thin 3`, chains in both
  directions of time, with the log-likelihood): p = 0.27, 0.59 and 0.59 with 7 items and 2 attributes, and
  0.63, 0.93 and 0.93 with 8 items and 3 attributes (`--n-attributes 3`; seeds 0 to 2). Of seven deliberate
  errors (300 data sets), six give p = 0.001 in both designs: both formulas printed in the paper (next
  item), no constraint on the patterns, exchanges always accepted, classes not drawn again after them, and
  replacements that ignore the constraints. The seventh, a lower bound of 0 for all effects, is not found: p
  = 0.58 with 2 attributes, 0.57 even with 1000 data sets, and 0.38 with 3 attributes. The test of the exact
  posterior, which has 2 attributes, rejects all seven
- The formulas printed in the paper do not give the posterior. In one of the problems above (4 persons, 6
  items) the exact posterior means of the inclusion probability and the number of active effects are 0.374 and
  6.86. The formulas used here give 0.374 and 6.86, the printed probability of an active effect 0.403 and
  7.46, the printed distribution of the inclusion probability 0.549 and 7.46, and both 0.526 and 7.95 (8 chains
  of 100,000 sweeps). With the first of them the result also depends on the order in which the effects are
  drawn, so it is not the posterior under another prior either. We have not seen the code of the authors,
  which may be right
- [`benchmarks/simulate_general_q_recovery.py`](../benchmarks/simulate_general_q_recovery.py):
  recovery of the Q-matrix by the general model in the design of Chen et al. (2020), with 20 items and
  success probabilities from 0.2 to 0.8 that rise with every required attribute (4 chains, 2000
  warm-up sweeps and 2000 draws, 50 data sets each). The paper does not give the values of its priors,
  so its rates are not compared. The columns are the number of data sets in which the posterior mode
  and `threshold_q_matrix()` are the true Q-matrix, the share of correct entries of both, the chains
  whose mean log-likelihood is more than 20 below that of the best, and the runs with an R-hat above
  1.05

  | Attributes | Persons | `rho` | Mode | Threshold | Entries | Chains behind | R-hat above 1.05 |
  |---|---|---|---|---|---|---|---|
  | 3 | 500 | 0 | 19 | 21 | 0.972, 0.984 | 1 of 200 | 29 |
  | 3 | 1000 | 0 | 34 | 41 | 0.990, 0.997 | 0 of 200 | 15 |
  | 3 | 1000 | 0.15 | 39 | 48 | 0.993, 0.999 | 1 of 200 | 12 |
  | 3 | 2000 | 0 | 35 | 50 | 0.993, 1.000 | 5 of 200 | 20 |
  | 4 | 500 | 0 | 4 | 0 | 0.967, 0.961 | 1 of 200 | 50 |
  | 4 | 1000 | 0 | 23 | 27 | 0.988, 0.992 | 3 of 200 | 49 |
  | 4 | 1000 | 0.15 | 27 | 26 | 0.992, 0.991 | 2 of 200 | 50 |
  | 4 | 2000 | 0 | 37 | 40 | 0.996, 0.997 | 21 of 200 | 46 |

  With 3 attributes the mode misses more often, as it counts tiny effects. Every run with a chain
  behind (32 of 400) has an R-hat of at least 1.147, so none goes unnoticed. With 4 attributes the
  default number of sweeps is too small for an R-hat below 1.05. In the first 12 data sets with 4
  attributes, 1000 persons and `rho` = 0, 5000 warm-up sweeps and 10,000 draws lower the median of the
  largest R-hat from 1.29 to 1.06 (5 of 12 at most 1.05) and take 6.6 times as long. The mode is right
  in the same 6 data sets, and the threshold in 8 instead of 7
- The recovery test of the general model has one data set of 1500 persons, 20 items and 3 attributes:
  `threshold_q_matrix()` is the true Q-matrix, and more than 95% of the entries of the posterior mode
  are right. With the 1000 persons, 15 items and 3 attributes of the [guide](guide.md) the largest
  R-hat is 1.21 and 1.14 (two keys) with the default settings, and 1.09 with 6000 draws
- [`benchmarks/compare_gibbs_diagnostics.py`](../benchmarks/compare_gibbs_diagnostics.py): R-hat,
  effective sample sizes and Monte Carlo standard errors against R posterior 1.8.1 on 6 sets of
  simulated chains (1e-8)
- [`tests/test_experimental_gibbs_checks.py`](../tests/test_experimental_gibbs_checks.py):
  `label_switching()` finds classes that were permuted by hand along a chain and between chains, and
  nothing in a well separated DINA model. In a data set of 200 persons the chains of the unconstrained
  G-DINA model reverse attributes and are flagged; with the monotonicity constraint they are not.
  `posterior_predictive_check()` agrees with an independent simulation in NumPy. For longitudinal models
  the expected proportions and associations across time points equal the enumeration over all paths
  (1e-12), and the p-values and predicted log odds ratios agree with an independent simulation of the
  paths. Labels exchanged by hand at all time points, or at a single one without invariant item
  parameters, are found
- [`benchmarks/simulate_gibbs_predictive_checks.py`](../benchmarks/simulate_gibbs_predictive_checks.py):
  posterior predictive checks of 80 simulated data sets (DINA, 500 persons, 14 items). With
  the right Q-matrix the overall p-value (log odds ratios) is below 0.05 in none, and 1.0% of the
  pairs lie outside (0.025, 0.975), fewer than the nominal 5% as the data are used twice. With a
  wrong attribute in one item the overall p-value is below 0.05 in all
- The same with three time points (`--longitudinal`; 80 data sets, 8 classes, attributes that are never
  forgotten, `no_forgetting=True`). With the right Q-matrix the overall p-value is below 0.05 in none,
  and 2.7% of the pairs lie outside (0.025, 0.975); with a wrong attribute it is below 0.05 in all. When
  an item gets easier at the last time point, the p-value of its proportion correct there is below 0.025
  in 94% (in none without the change), but the overall p-value is below 0.05 in only one. With
  unrestricted transitions and their default prior, Dir(1), the overall p-value is below 0.05 in 59%
  although the Q-matrix is right: the prior makes the classes less stable over time than they are. With
  Dir(0.1) it is in none
- [`benchmarks/compare_gibbs_dina.py`](../benchmarks/compare_gibbs_dina.py): `fit_gibbs()` for the
  DINA model against the draws of R dina 2.0.3, which has the same uniform priors, in simulated data of
  40 and 500 persons (3 attributes) and the ECPE data. Both ran 8 chains of 10,000 draws after 1000
  warm-up sweeps. If both sample the same posterior, the 16 chains are exchangeable. A permutation test
  of the chain means of all item parameters and class proportions gives p = 0.75, 0.56 and 0.85, and of
  the chain standard deviations 0.10, 0.67 and 0.44. The posterior means differ by at most 0.031
  posterior standard deviations and the standard deviations by at most 2.7%. With the prior Beta(1, 2)
  instead of Beta(1, 1) for the slip parameters in `fit_gibbs()` only, the test of the means gives 0.0006
  or less in all three. In a first round with 4 chains of 20,000 draws we compared each mean with its
  Monte Carlo standard error. The root mean square of these ratios was 1.36 in the ECPE data, instead of
  about 1. That does not say whether the samplers differ, as the parameters depend on each other, so we
  replaced it by the test above. The draws are not used as reference values in the tests
- The article of Culpepper (2015) was not available; the full conditionals of the DINA model
  were checked against the source of its R package dina. Those of the G-DINA model and of the items on the logit scale were checked against the accepted manuscripts of
  Yamaguchi & Templin (2022) and Balamuta & Culpepper (2022)

### Model, item and person fit

- [`benchmarks/compare_model_comparison.py`](../benchmarks/compare_model_comparison.py): `compare_fits()` of DINA, DINO, ACDM and
  G-DINA on the ECPE data against R GDINA `anova()` (AIC, BIC, CAIC, SABIC and the tests against
  G-DINA) and R CDM `IRT.compareModels()` (all pairs with different numbers of parameters; no
  SABIC). The deviances agree within 0.001 with GDINA and within 0.04 with CDM, whose ACDM fit
  stops slightly below the maximum of the likelihood ([`tests/test_compare.py`](../tests/test_compare.py))
- [`benchmarks/compare_m2.py`](../benchmarks/compare_m2.py): M2, RMSEA2 and SRMSR against R GDINA `modelfit()`. For DINA, DINO,
  LLM and RRUM (including missing data) the values evaluated at GDINA's estimates agree
  ([`tests/test_m2.py`](../tests/test_m2.py)). When the marginal probabilities do not locally identify the model (ACDM
  with the saturated distribution, G-DINA items requiring all three attributes, ...), flexpydcm
  counts the degrees of freedom from the rank of the Jacobian while GDINA counts parameters, so
  M2 differs. With structural models GDINA uses the mean of the posterior probabilities for the
  marginal probabilities, so the values differ as well
- [`benchmarks/compare_relative_fit.py`](../benchmarks/compare_relative_fit.py): TLI and CFI of `m2()`.
  R GDINA and CDM do not report them, so they are not compared with a DCM package end to end. The
  M2 of the independence model agrees with R mirt (relative 1e-8) and flexpyirt (1e-12), and with
  the general quadratic form computed from the margins, also with missing responses. TLI and CFI
  at GDINA's estimates of DINA, DINO, LLM and RRUM agree with mirt's formulas applied to GDINA's
  M2 (relative 1e-7; complete data) ([`tests/test_relative_fit.py`](../tests/test_relative_fit.py))
- [`benchmarks/compare_sequential_m2.py`](../benchmarks/compare_sequential_m2.py): `m2()` of the sequential DINA, G-DINA and A-CDM (DINA
  and G-DINA also with 5% missing responses) on `sim21seqDINA` against R GDINA `modelfit()`.
  SRMSR agrees to a relative 1e-8. GDINA's M2 and RMSEA2 do not: the means and cross-products
  of the scores leave directions of every item with several steps unidentified, so the rank of
  their Jacobian (the same in GDINA and flexpydcm) is 16 below the number of parameters, and
  GDINA still takes df = s - q with part of the orthogonal complement (e.g. G-DINA: GDINA
  M2 = 89.21 with df = 86, flexpydcm 96.66 with df = 102). M2 is therefore compared with the
  quadratic form computed in R from the matrices `modelfit()` builds (Jacobian, covariance of
  the margins, residuals) with the whole orthogonal complement, which agrees to a relative
  1.5e-11 ([`tests/test_sequential_m2.py`](../tests/test_sequential_m2.py))
- [`benchmarks/compare_item_fit.py`](../benchmarks/compare_item_fit.py): item fit against R GDINA `itemfit()`. GDINA approximates the
  expected values by simulating responses and flexpydcm computes them exactly, so the expected
  values and z agree within simulation error, while the observed values and the multiple
  comparison adjustment agree ([`tests/test_item_fit.py`](../tests/test_item_fit.py)). With missing data flexpydcm uses the
  number of respondents for the standard errors and GDINA the total number of persons
- [`benchmarks/compare_person_fit.py`](../benchmarks/compare_person_fit.py): the appropriateness tests against R CDM
  `personfit.appropriateness()` given flexpydcm's estimates (ECPE with G-DINA, also with
  missing responses, and fraction subtraction with DINA). The person log-likelihood agrees to
  5e-12, and where both reach the same maximum rho to 2e-6 and the statistic to 1e-4 (CDM uses
  finite differences). For 1.5% to 6.5% of persons CDM stops at a lower stationary point
  of the person likelihood, which can have several local maxima; flexpydcm searches a grid
  first and is never below CDM ([`tests/test_person_fit.py`](../tests/test_person_fit.py))
- **The appropriateness tests reject too often under the true model**
  ([`benchmarks/simulate_appropriateness.py`](../benchmarks/simulate_appropriateness.py)). Share of 8,000 regular persons with
  p < 0.05 at the estimates (1,000 persons per data set, guessing and slip 0.2; "all" and "none": the
  persons who master all attributes or none; "others": the remaining classes):

  | Model | Items | Attributes | high: overall | all | others | low: overall | none | others |
  |---|---|---|---|---|---|---|---|---|
  | DINA | 12 | 3 | 0.152 | 0.896 | 0.049 | 0.063 | 0.331 | 0.030 |
  | DINA | 24 | 3 | 0.158 | 0.861 | 0.063 | 0.084 | 0.416 | 0.043 |
  | DINA | 48 | 3 | 0.133 | 0.681 | 0.057 | 0.094 | 0.388 | 0.055 |
  | DINA | 96 | 3 | 0.103 | 0.484 | 0.046 | 0.076 | 0.271 | 0.047 |
  | DINA | 240 | 3 | 0.073 | 0.248 | 0.049 | 0.064 | 0.156 | 0.050 |
  | DINA | 24 | 2 | 0.157 | 0.476 | 0.059 | 0.080 | 0.217 | 0.035 |
  | DINA | 24 | 5 | 0.091 | 0.987 | 0.065 | 0.079 | 0.671 | 0.063 |
  | G-DINA | 24 | 3 | 0.128 | 0.698 | 0.052 | 0.126 | 0.760 | 0.046 |
  | G-DINA | 96 | 3 | 0.101 | 0.407 | 0.056 | 0.102 | 0.433 | 0.056 |

  "others" leaves out both extreme classes. The generating values give similar rates: with 24 items
  "high: all" is 0.564 to 0.987 and "low: none" 0.193 to 0.782. So do 250 or 4,000 persons per data set. R CDM gives the same decision for every person (4,000 persons, 24 items)
- The cause is not the mixture of chi-square distributions: when the test is given the true class, it
  rejects 4% to 5% already with 12 items. The class is unknown, however, and the marginal likelihood
  sums over all classes. At a large rho the other classes explain the responses of a person who masters
  everything too (with guessing and slip 0.2, a person who masters nothing and has rho = 0.75 answers
  like one), so the likelihood ratio gains the prior probability of these classes. When only the
  proportion pi of the true class changes, the median statistic of "high" follows
  2 log(1 / pi): 7.79 against 7.82 for pi = 0.02 and 4.04 against 4.16 for pi = 0.125. For "low" it
  is smaller (4.20 and 2.32)
- `person_fit(likelihood="conditional")`, the tests within the class a person is classified into, is
  flexpydcm's own variant and has no reference implementation. It equals the default test of a model
  with only that class (1e-9), and rho and the statistic agree with the root of the score function
  found by SciPy (1e-8)
  ([`tests/test_person_fit_conditional.py`](../tests/test_person_fit_conditional.py))
- The tests within the class reject regular persons less often. Same simulation, 3 attributes, "varied":
  guessing and slip drawn from 0.05 to 0.35 for every item. Each cell gives the default and then the
  test within the class:

  | Model | Items | Guessing, slip | high: overall | high: all | low: overall | low: none |
  |---|---|---|---|---|---|---|
  | DINA | 12 | 0.2 | 0.152, 0.022 | 0.896, 0.113 | 0.063, 0.036 | 0.331, 0.166 |
  | DINA | 24 | 0.2 | 0.158, 0.040 | 0.861, 0.077 | 0.084, 0.040 | 0.416, 0.105 |
  | DINA | 48 | 0.2 | 0.133, 0.049 | 0.681, 0.069 | 0.094, 0.045 | 0.388, 0.092 |
  | DINA | 12 | varied | 0.117, 0.021 | 0.668, 0.076 | 0.073, 0.024 | 0.332, 0.106 |
  | DINA | 24 | varied | 0.120, 0.041 | 0.597, 0.098 | 0.083, 0.033 | 0.364, 0.083 |
  | DINA | 48 | varied | 0.090, 0.043 | 0.393, 0.054 | 0.085, 0.044 | 0.314, 0.073 |
  | DINA | 96 | varied | 0.067, 0.047 | 0.196, 0.043 | 0.064, 0.047 | 0.194, 0.067 |
  | G-DINA | 24 | 0.2 | 0.128, 0.026 | 0.698, 0.081 | 0.126, 0.022 | 0.760, 0.065 |
  | G-DINA | 12 | varied | 0.081, 0.014 | 0.443, 0.071 | 0.085, 0.012 | 0.469, 0.066 |
  | G-DINA | 24 | varied | 0.100, 0.029 | 0.491, 0.104 | 0.093, 0.026 | 0.501, 0.086 |
  | G-DINA | 48 | varied | 0.102, 0.046 | 0.394, 0.075 | 0.106, 0.048 | 0.417, 0.080 |

- **The tests within the class miss strongly aberrant persons.** Share of all persons with p < 0.05 when a
  share rho of the responses is replaced by correct (high) or incorrect (low) ones, guessing and slip
  varied:

  | Model | Items | Type | Test | rho = 0.1 | 0.2 | 0.3 | 0.5 | 0.7 |
  |---|---|---|---|---|---|---|---|---|
  | DINA | 24 | high | default | 0.256 | 0.462 | 0.646 | 0.867 | 0.910 |
  | DINA | 24 | high | within the class | 0.134 | 0.244 | 0.307 | 0.274 | 0.255 |
  | DINA | 48 | high | default | 0.343 | 0.672 | 0.870 | 0.948 | 0.921 |
  | DINA | 48 | high | within the class | 0.277 | 0.556 | 0.652 | 0.346 | 0.237 |
  | DINA | 48 | low | default | 0.269 | 0.504 | 0.677 | 0.835 | 0.917 |
  | DINA | 48 | low | within the class | 0.201 | 0.354 | 0.392 | 0.370 | 0.578 |
  | DINA | 96 | high | default | 0.504 | 0.862 | 0.944 | 0.981 | 0.956 |
  | DINA | 96 | high | within the class | 0.478 | 0.823 | 0.833 | 0.278 | 0.323 |
  | G-DINA | 24 | high | default | 0.165 | 0.271 | 0.389 | 0.664 | 0.867 |
  | G-DINA | 24 | high | within the class | 0.054 | 0.088 | 0.122 | 0.181 | 0.341 |
  | G-DINA | 48 | high | default | 0.271 | 0.509 | 0.695 | 0.861 | 0.910 |
  | G-DINA | 48 | high | within the class | 0.172 | 0.304 | 0.351 | 0.338 | 0.382 |

  The aberrant responses move the person to another class, which explains them: with 48 DINA items
  98% of the regular persons are classified correctly, and 23% at rho = 0.5 (high). Given the true
  class, the test rejects 95% there. More items do not help. With critical values that reject 5% of
  the regular persons for both tests, the test within the class has slightly more power at rho = 0.1
  (0.295 against 0.225 for 48 DINA items, high) and much less at rho = 0.5 (0.349 against 0.908)
- Item, item-pair and person fit of sequential models are not compared with R. The `itemfit()` of R
  GDINA for sequential models is experimental and far off even for fitting models. The extension of
  the item and pair statistics to polytomous scores is flexpydcm's own: we found no paper that
  defines it. With one step per item all statistics equal the binary ones (relative 1e-7), and they
  agree with a separate calculation by loops over the probabilities of all pairs of scores (1e-8)
  ([`tests/test_sequential_item_person_fit.py`](../tests/test_sequential_item_person_fit.py))
- [`benchmarks/simulate_sequential_fit.py`](../benchmarks/simulate_sequential_fit.py): rejection rates and power of these
  statistics at the 5% level (DINA, 12 items with 1 to 3 steps, 1,000 persons, 240 data sets).
  At the generating values the proportions reject in 5.5%, the correlations in 7.5% (the standard
  error 1 / sqrt(N - 3) is an approximation) and the log odds ratios in 4.8% of the cases, and
  `lz` has mean -0.003 and variance 1.002. **At the estimates the tests are conservative**: 0% for
  the proportions, which the fit reproduces, 2.8% for the correlations, 1.5% for the log odds ratios
  (also because of the Bonferroni correction over the steps) and 3.8% for `lz`
- Power in the same script: when 5%, 10% or 15% of the persons repeat their score of one item on
  another, the pair is found after the Holm correction over all pairs in 2%, 28% and 87% of the data
  sets by the correlation and in 1%, 18% and 80% by the log odds ratio. A test of every pair of steps
  finds the pair equally often. A wrong q-vector of one step was found in every data set. `lz` flags
  37% of the persons who answer half of the 12 items at random
- The appropriateness tests are not reported for sequential models. With the attempted steps as
  binary items, the test of high responding rejects 16% of regular persons at the 5% level, at the
  generating values. For 12 binary items it rejects as many (16%)

### Discrimination indices

- [`benchmarks/compare_discrimination.py`](../benchmarks/compare_discrimination.py): `discrimination()` against R GDINA
  `extract(fit, "discrim")` (GDI and P(1) - P(0), which agree to 1e-14) and R CDM `cdi.kli()` (CDI of
  the items, attributes and test, which agree to 3e-10), evaluated at each package's estimates of
  the DINA and G-DINA models; the CDI also with an attribute hierarchy.
  The formulas of the CDI were checked against the source of CDM, not the text of the articles
  ([`tests/test_discrimination.py`](../tests/test_discrimination.py))

### Classification accuracy

- [`benchmarks/compare_classification.py`](../benchmarks/compare_classification.py): agrees with R CDM `cdm.est.class.accuracy()`
  (`Pa_est`, `Pc_est`; MAP and MLE; patterns and attributes) and GDINA `CA()` (`tau`, `tau_k`,
  `tau_l`), evaluated at each package's estimates and including missing data
  ([`tests/test_classification.py`](../tests/test_classification.py))
- [`benchmarks/compare_sequential_classification.py`](../benchmarks/compare_sequential_classification.py): `classification_accuracy()` of the
  sequential DINA and G-DINA (and G-DINA with 5% missing responses) on `sim21seqDINA` against
  R GDINA `CA()`: the accuracies `tau`, `tau_k`, `tau_l` and the classification matrix agree to
  3e-10 at GDINA's estimates and to 4e-9 from flexpydcm's own fit. The consistency is not
  compared: GDINA's `gamma` is another estimator (the agreement of two draws from a person's
  posterior; 0.59 against flexpydcm's 0.52 for the G-DINA), and CDM, whose `Pc_est` flexpydcm
  matches for binary items, has no sequential model
  ([`tests/test_sequential_classification.py`](../tests/test_sequential_classification.py))
- [`benchmarks/compare_mc_classification.py`](../benchmarks/compare_mc_classification.py): MC-DINA fits of `data.cdm01`, the same
  data with 5% missing responses, and simulated data against R CDM. CDM's `cdm.est.class.accuracy()`
  stops with an error for an `mcdina` fit, in the part that simulates responses, so its own function is
  evaluated without that part: `Pa_est` agrees to 3e-11 and `Pc_est` to 2e-6 (CDM adds 1e-7 to its
  terms). The likelihood ratio test of uncoded against coded distractors, the AIC and the BIC agree with
  CDM's `anova()` and fits to 3e-6
- [`tests/test_mc_classification.py`](../tests/test_mc_classification.py): `classification_accuracy()` and the accuracy,
  consistency, sensitivity and specificity of `reliability()` equal a calculation from the definitions,
  with a separately computed posterior, to 1e-10 (MC-DINA by EM and VB, MC-rDINA in both orders; also
  with 10% missing responses). MC-rDINA has no reference implementation. `wald()` equals the test from
  the information matrix of a likelihood written in the option probabilities, for a linear and a
  nonlinear hypothesis
- [`benchmarks/simulate_mc_classification.py`](../benchmarks/simulate_mc_classification.py): the estimated accuracy and
  consistency of the patterns against the shares counted with known classes and a second
  administration (means of 20 data sets, 2 with 20,000 persons; 3 attributes, 8 MC-DINA items, 10 items
  otherwise). The estimates are too high in small samples, for multiple-choice and binary items
  alike, and right in large ones. The differences between the rows also reflect the items

  | Model | Persons | Accuracy: estimated | actual | Consistency: estimated | actual |
  |---|---|---|---|---|---|
  | MC-DINA, EM | 500 | 0.786 | 0.749 | 0.645 | 0.596 |
  | MC-DINA, EM | 1000 | 0.773 | 0.752 | 0.626 | 0.602 |
  | MC-DINA, EM | 20000 | 0.765 | 0.761 | 0.613 | 0.606 |
  | MC-DINA, VB | 500 | 0.778 | 0.748 | 0.634 | 0.599 |
  | MC-DINA, VB | 1000 | 0.768 | 0.752 | 0.619 | 0.603 |
  | MC-DINA, VB | 20000 | 0.765 | 0.761 | 0.613 | 0.606 |
  | MC-rDINA, VB | 500 | 0.657 | 0.587 | 0.481 | 0.409 |
  | MC-rDINA, VB | 1000 | 0.639 | 0.597 | 0.460 | 0.418 |
  | MC-rDINA, VB | 20000 | 0.624 | 0.623 | 0.441 | 0.439 |
  | DINA (binary), EM | 500 | 0.659 | 0.619 | 0.484 | 0.443 |
  | DINA (binary), EM | 1000 | 0.644 | 0.622 | 0.466 | 0.451 |
  | DINA (binary), EM | 20000 | 0.629 | 0.626 | 0.447 | 0.446 |
  | DINA (binary), VB | 500 | 0.654 | 0.620 | 0.477 | 0.445 |
  | DINA (binary), VB | 1000 | 0.642 | 0.622 | 0.464 | 0.452 |
  | DINA (binary), VB | 20000 | 0.629 | 0.626 | 0.447 | 0.446 |
  | G-DINA (binary), EM | 500 | 0.676 | 0.592 | 0.498 | 0.423 |
  | G-DINA (binary), EM | 1000 | 0.650 | 0.612 | 0.465 | 0.437 |
  | G-DINA (binary), EM | 20000 | 0.631 | 0.629 | 0.449 | 0.449 |

  With `--lr` the script tests a true restriction with `lr_test()` (uncoded against coded distractors
  of two MC-DINA items, 2000 persons, 500 data sets): the statistic has mean 7.9 and variance 15.5 with
  8 degrees of freedom, and 3.6% of the 5% tests reject

### Attribute reliability

- [`benchmarks/compare_reliability.py`](../benchmarks/compare_reliability.py): neither R CDM nor GDINA reports the measures
  of `reliability()` beyond the accuracy and the consistency. They are compared with the R functions
  of measr 2.1.0 that compute them, evaluated at flexpydcm's posterior probabilities of the DINA and
  G-DINA models; no model is fitted with measr. The agreement, kappa, lambda, Youden's index,
  sensitivity and specificity agree to 4e-10, and the tetrachoric correlations (including the
  test-retest reliability) to 2e-5, within the tolerance of measr's optimiser. measr squares the
  tetrachoric correlation of the accuracy, flexpydcm does not. The formulas were checked against
  the source of measr, not the text of the articles
- [`tests/test_reliability.py`](../tests/test_reliability.py) also checks a test of one item calculated by hand, and that
  the measures agree within 0.025 with 40,000 simulated persons who take the test twice

### Bootstrap

- [`benchmarks/compare_bootstrap.py`](../benchmarks/compare_bootstrap.py): standard errors of `bootstrap()` against R GDINA
  `bootSE()` with 500 replicates each, on 800 simulated persons and 10 items (DINA nonparametric
  and parametric, G-DINA nonparametric, ACDM parametric). The two draw different replicates, so
  they agree up to Monte Carlo error (a standard deviation of about 4.5% per ratio): the ratios
  are 0.89 to 1.10, their means per model 0.99 to 1.01 for the item parameters and 0.96 to 1.03
  for the class proportions ([`tests/test_bootstrap_gdina.py`](../tests/test_bootstrap_gdina.py))
- [`tests/test_bootstrap.py`](../tests/test_bootstrap.py): with 5,000 persons and the G-DINA model the standard errors
  agree with the asymptotic ones (mean ratio within 3%, 800 replicates), and single replicates
  agree with `fit()` on the same resampled data, also with multiple groups, sequential items,
  polytomous attributes, the independence model, monotone, fixed and equal parameters, and `EM`
  with priors or a fixed mastery proportion. `bootSE()` was not compared for those models

### Plausible values

The frequencies of the drawn patterns converge to posteriors computed separately with NumPy; for
longitudinal models, to the joint posterior of every path by enumeration.
`pool_plausible_values()` matches R mitools `MIcombine()` (estimate, total variance, degrees of
freedom) and mice `pool.scalar()` (Barnard-Rubin degrees of freedom)
(`benchmarks/compare_plausible_pooling.py`).

### Item-level model tests and DIF

- [`benchmarks/compare_item_model_tests.py`](../benchmarks/compare_item_model_tests.py): the Wald tests per item agree with R GDINA
  `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` evaluated at GDINA's estimates,
  and the likelihood ratio tests agree with the deviance differences of the reduced models
  refitted in GDINA ([`tests/test_item_model_tests.py`](../tests/test_item_model_tests.py))
- [`benchmarks/compare_sequential_item_model_tests.py`](../benchmarks/compare_sequential_item_model_tests.py): the tests of reduced models per step of
  the sequential G-DINA model on `sim21seqDINA` (13 steps requiring two or three attributes,
  also with 5% missing responses) against R GDINA `modelcomp()`. The Wald statistics agree
  with `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` to a relative 1e-10 at
  GDINA's estimates and to 7e-9 from flexpydcm's own fit, with the same degrees of freedom
  and Holm-adjusted p-values; the likelihood ratio statistics agree to 1.5e-10 with the
  deviance differences of the steps refitted in GDINA
  ([`tests/test_sequential_item_model_tests.py`](../tests/test_sequential_item_model_tests.py))
- [`benchmarks/compare_multigroup_item_model_tests.py`](../benchmarks/compare_multigroup_item_model_tests.py): the tests of reduced models in
  two-group fits against R GDINA. With every item shared, the Wald statistics agree with
  `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` to a relative 4e-6 and the likelihood
  ratio statistics with the deviance differences of the refitted models to 2e-10. `modelcomp()` has
  no joint test of an item that is free across groups (it tests the virtual item of every group by
  itself), so for two such items the joint Wald statistic is computed in the R script from GDINA's
  estimates and covariance; it agrees to a relative 1e-6, and the likelihood ratio statistic with
  the refit that replaces both virtual items to 2e-10
  ([`tests/test_multigroup_item_model_tests.py`](../tests/test_multigroup_item_model_tests.py))
- `FitResult.wald()` is not compared with R directly. Its linear hypotheses reproduce the
  statistics of `item_model_tests()` (which agree with R GDINA, above) and `dif()`, and its
  nonlinear ones a delta method worked out by hand ([`tests/test_wald.py`](../tests/test_wald.py))
- `FitResult.lagrange()` has no reference implementation in R for diagnostic models. The score agrees
  with numerical derivatives of a likelihood in plain NumPy, and the observed information with those
  of the score ([`tests/test_lagrange.py`](../tests/test_lagrange.py)). In simulated samples of 10000
  to 20000 persons the statistics agree with the likelihood ratio and Wald tests of the released
  models within 3 to 10% ([`tests/test_lagrange_lr.py`](../tests/test_lagrange_lr.py)). When the DINA
  model holds, 5% tests of the item models reject in 8.0% of the cases with 500 persons and 6.5% with
  2000 ([`benchmarks/lagrange_size.py`](../benchmarks/lagrange_size.py)), so p-values are somewhat too
  small in small samples. For items of the ECPE data that the DINA model does not fit, the default
  (`information="opg"`) stays close to the likelihood ratio, while the observed information gives a
  statistic several times larger (E7) or none (E12)
- `FitResult.profile_ci()` has no reference implementation in R. At its end points the likelihood
  ratio computed with a plain NumPy likelihood maximised by SciPy equals the critical value to 0.005,
  also for an item with a guessing probability of 0; the intervals agree with a grid of fits with the
  parameter fixed (`Model.fix()`, `EM(fixed_mastery=...)`), do not depend on the link, and are within
  6% of the intervals from the standard errors with 20000 persons
  ([`tests/test_profile_ci.py`](../tests/test_profile_ci.py)). The coverage has not been simulated
- [`benchmarks/compare_dif.py`](../benchmarks/compare_dif.py): the DIF Wald test agrees with R GDINA `dif(SE.type = 3)` (when the
  covariance between groups is left out as in GDINA; flexpydcm includes it by default, which
  gives larger values), and the likelihood ratio test agrees with the log-likelihood difference
  from refitting in CDM with the item group-specific ([`tests/test_dif.py`](../tests/test_dif.py))
- [`benchmarks/compare_sequential_dif.py`](../benchmarks/compare_sequential_dif.py): group-specific items and DIF tests of the sequential
  DINA and G-DINA on `sim21seqDINA` in two random groups (item 14 lowered in the second), every
  item freed in turn with all its steps, against R GDINA. The likelihood ratio agrees to 2e-10
  with the log-likelihood difference of `GDINA(group =, sequential = TRUE)` fits in which the
  item of the second group is a virtual item of its own. GDINA's `dif(sequential = TRUE,
  SE.type = 3)` tests every step by itself without the covariance between groups; flexpydcm's
  statistic of a step computed that way agrees to a relative 2.4e-7. `dif()` tests an item
  once over its steps with the whole covariance, which `dif()` of GDINA does not report; it
  agrees to a relative 2.5e-7 with the same quadratic form computed in R from the estimates
  and the covariance of the model that GDINA's `dif()` fits. The likelihood ratio test
  flags item 14 (with the DINA also item 16) ([`tests/test_sequential_dif.py`](../tests/test_sequential_dif.py))
- [`benchmarks/compare_dif_screen.py`](../benchmarks/compare_dif_screen.py): the likelihood ratio tests of `dif(anchors=)` with six
  anchors and with none agree with R GDINA `dif(method = "LR", anchor.items =)` to 3e-4 (GDINA at
  its default convergence criterion; DINA, two groups, 10 items of which four have DIF). On these
  data `dif_screen(scheme="add_sequential", p_adjust="none")` ends with the same anchors and tests
  as GDINA's forward anchor item search (Ma, Terzi & de la Torre, 2021), though the search tests
  every item again in every round. The Wald tests with given anchors, `"drop_sequential"` and the
  adjusted p-values within the rounds have not been compared with R: the rounds are checked
  against `dif()` and against models fitted one by one ([`tests/test_dif_screen.py`](../tests/test_dif_screen.py))
- [`benchmarks/simulate_dif_screen.py`](../benchmarks/simulate_dif_screen.py): the same design in 100 simulated data sets, with
  unadjusted likelihood ratio tests at level 0.05. Without purification (`"drop"`) 42% of the
  items without DIF are flagged; with `"add_sequential"` 4.3%. `"drop_sequential"` never removes
  a flag, so 44% stay flagged, but its tests against the final anchors reject 5.0% (5.3% for
  `"add_sequential"`). Every item with DIF is found by all schemes
- `dif_effect_sizes()` has not been compared with R. [`tests/test_dif_effect_sizes.py`](../tests/test_dif_effect_sizes.py) checks it
  against values calculated by hand from the item parameters and class proportions, for binary
  and sequential items. The definitions of the signed, unsigned and maximum difference were
  checked against the source of `empirical_ES()` in R mirt, not the text of the articles

### Q-matrix and number of attributes

- [`benchmarks/compare_q_validation.py`](../benchmarks/compare_q_validation.py): the PVAF table and the suggested Q-matrix agree with R
  GDINA `Qval(method = "PVAF")`, and the p-values of the stepwise Wald tests (first step) and the
  suggested Q-matrix agree with `Qval(method = "wald")` ([`tests/test_q_validation.py`](../tests/test_q_validation.py)). Three
  misspecified items return to their true q-vectors with both methods
- [`benchmarks/compare_q_hull.py`](../benchmarks/compare_q_hull.py): the Hull method against R cdmTools 1.0.6
  `valQ(iterative = "none")` on the data of `compare_q_validation.py`. At GDINA's estimates
  McFadden's R2 agrees to a relative 7e-7 and the ratios of slopes to 6e-9; with the PVAF the
  ratios agree to 3e-5 (cdmTools takes the PVAF from GDINA rounded to 8 digits). The hull
  vertices and the suggested Q-matrices are the same, also from flexpydcm's own fit
  ([`tests/test_q_hull.py`](../tests/test_q_hull.py)). The strict identifiability conditions for the DINA model agree with
  `is.Qid(model = "DINA")` on 251 random Q-matrices, and the generic ones on the 237 that
  flexpydcm decides; the other cases of Gu & Xu (2021) are checked by the examples of the
  paper. `is.Qid()` for other models is not used as a reference (it does not test the
  diagonals of the two blocks of the sufficient condition). cdmTools was not installed but
  sourced from its CRAN package (see the benchmark)
- [`benchmarks/compare_sequential_q_validation.py`](../benchmarks/compare_sequential_q_validation.py): Q-matrix validation of the sequential
  G-DINA on `sim21seqDINA` (the Q-matrix the data were simulated with, the same with 5% missing
  responses, and a Q-matrix with three wrong steps) against R GDINA `Qval()`. At GDINA's
  estimates the variances agree to a relative 1.3e-7, the PVAF to 3.1e-8 and the logarithms of
  the p-values of the stepwise Wald tests (first step) to 1e-8; from flexpydcm's own fit the
  PVAF agrees to 2.5e-10. The suggested Q-matrices are the same as `Qval(method = "PVAF")` and
  `Qval(method = "wald")` in every case. Stepwise Wald returns the simulated Q-matrix in all
  three cases; PVAF with the cutoff 0.95 differs from it in 7 to 9 of the 40 steps, as GDINA
  does ([`tests/test_sequential_q_validation.py`](../tests/test_sequential_q_validation.py))
- Q-matrix estimation (`StochasticVB`): no numerical comparison. The authors' code is in Julia
  and the method is random, so [`tests/test_q_estimation.py`](../tests/test_q_estimation.py) checks instead that the evidence
  lower bound of a full batch equals that of `fit(..., method=VB())`, that the same seed gives
  the same result, that the true Q-matrix is kept when the search starts from it, and that the
  Q-matrix is recovered in simulated data under a small-scale condition of Oka & Okada (2023)
  (DINA, 3 attributes, 20 items, 1000 persons, guessing = slip = 0.2; at least 93% of the
  entries after aligning the attributes, as in the paper)
- Q-matrix estimation (`PenalizedEM`): no R package implements it, so there is no numerical
  comparison. [`tests/test_q_penalized.py`](../tests/test_q_penalized.py) checks the kernel against other computations: with
  no penalty and the coefficients outside the true q-vectors fixed at zero, the log-likelihood
  equals that of `fit()` with the G-DINA model (to 1e-6); the M-step of an item equals the
  solution of a general-purpose optimiser (scipy L-BFGS-B); at convergence the stationarity
  conditions of the penalised likelihood hold (lasso, SCAD and truncated lasso). In the design
  of Chen et al. (2015) (DINA, 18 items, 3 attributes, guessing = slip = 0.2) with 2000
  persons, SCAD and the truncated lasso return the true Q-matrix and the lasso at least 95%
  of its entries. The rule for the penalty weight (BIC after a refit) is flexpydcm's; the
  paper gives no formula
- [`benchmarks/compare_q_factor.py`](../benchmarks/compare_q_factor.py): the factor loading method against R cdmTools 1.0.6
  `estQ()`, psych `fa(fm = "uls", rotate = "oblimin")` and sirt `tetrachoric2()` on simulated
  data (DINA, 3 attributes, 20 items, 2000 persons): tetrachoric correlations to 3e-5 (sirt
  stops its iterations early), rotated loadings, communalities and factor correlations to
  4e-5 with 2, 3 and 4 factors, and the same Q-matrix with the item-mean and the factor-mean
  cut-off. The reference values are used by [`tests/test_q_factor.py`](../tests/test_q_factor.py). cdmTools' bootstrap of
  the Q-matrix and its `criterion = "loaddiff"` are not implemented
- Number of attributes: the eigenvalues of `parallel_analysis()` equal R's `eigen(cor(X))`;
  the permuted reference eigenvalues and the suggestion are not compared with cdmTools'
  `paK()` (different random numbers). `compare_n_attributes()` is not compared with cdmTools'
  `modelcompK()`, which validates the Q-matrices with the Hull method; its criteria are those
  of `fit()` with the same Q-matrix. On the simulated DINA data above (3 attributes)
  it suggests 4 attributes with the default G-DINA fit, whichever validation method is used:
  an item that requires two attributes together is described almost as well by one more
  attribute with fewer parameters. With `item_model=DINA()` and the PVAF or stepwise Wald
  validation it suggests 3. Treat its suggestion with care

### Nonparametric methods

- [`benchmarks/compare_nonparametric.py`](../benchmarks/compare_nonparametric.py): `classify()` against R NPCDTools 1.3.0 `NPC()` and
  `GNPC()` on the ECPE and fraction subtraction data and on responses simulated from the A-CDM
  (4 attributes, 24 items, 400 persons). For NPC (Hamming and weighted Hamming with the AND
  gate, Hamming with the OR gate, and the penalised distance), the distances agree to 6e-13,
  the numbers of tied patterns are the same and so are the classes of every person without a
  tie. NPCDTools breaks ties at random, so GNPC is compared iteration by iteration: from
  NPCDTools' classes of the previous iteration, flexpydcm's ideal responses agree to 5e-16 and
  its classes of the persons without a tie are the same, in every iteration of all six runs
  (both starting classifications). Where NPCDTools gives the same result for every seed and no
  tie occurs (ECPE from NPC, the simulated data from the proportional start), the final
  classes, ideal responses and number of iterations are the same. Elsewhere the result depends
  on how the ties are broken: GNPC stops at a fixed point, and different draws reach different
  ones (on the fraction subtraction data from NPC, flexpydcm's total distance is 722.4 and
  NPCDTools' 751.2). flexpydcm keeps the current class of a person whose class is among the
  tied ones; NPCDTools redraws it, and on the fraction subtraction data from the proportional
  start it cycles until `max.iter`, while flexpydcm converges in 5 iterations at the same total
  distance ([`tests/test_nonparametric.py`](../tests/test_nonparametric.py)). Missing responses and the empty-group value have
  no reference in NPCDTools (which accepts no missing responses) and are checked by direct
  computation
- [`benchmarks/simulate_nonparametric.py`](../benchmarks/simulate_nonparametric.py): proportion of persons whose whole pattern is
  recovered (PAR), averaged over 50 replications (3 attributes, 20 items, uniform class
  proportions; DINA and A-CDM with guessing = slip = 0.2, G-DINA with random item
  probabilities). EM uses the saturated distribution and the MAP pattern.

| model | N | NPC | GNPC | EM (true model) | EM (G-DINA) |
|---|---:|---:|---:|---:|---:|
| DINA | 30 | 0.827 | 0.820 | 0.788 | 0.741 |
| DINA | 100 | 0.824 | 0.811 | 0.817 | 0.778 |
| DINA | 500 | 0.828 | 0.815 | 0.828 | 0.822 |
| A-CDM | 30 | 0.641 | 0.760 | 0.719 | 0.719 |
| A-CDM | 100 | 0.631 | 0.764 | 0.723 | 0.702 |
| A-CDM | 500 | 0.628 | 0.774 | 0.781 | 0.775 |
| G-DINA | 30 | 0.641 | 0.774 | 0.725 | 0.725 |
| G-DINA | 100 | 0.632 | 0.780 | 0.740 | 0.740 |
| G-DINA | 500 | 0.641 | 0.785 | 0.803 | 0.803 |

NPC suits DINA data only; GNPC classifies better than EM in small samples and nearly as well
at N = 500, as reported by Chiu, Sun & Bian (2018)

- [`benchmarks/compare_mcnpc_qr.py`](../benchmarks/compare_mcnpc_qr.py): `MCNPC` and `refine_q_matrix()` against NPCDTools 1.3.0
  `MCNPC()` and `QR()`. MC-NPC on responses and option-level Q-matrices generated by NPCDTools
  (3 attributes with 4 options, 4 attributes with 5 options, 300 persons each, some
  distractors not nested in the key): the distances agree to 1e-14, and the ties and the
  classes of the persons without a tie are the same (ties counted up to rounding; NPCDTools
  compares the sums of its fractional weights exactly). QR is traced step by step on DINA data
  with 4 misspecified entries (3 attributes, 20 items, 500 persons) and on ECPE: from
  NPCDTools' Q-matrix and classes of every step, the RSS of the items and of every candidate
  q-vector agree exactly, and so do the updates. On the simulated data NPCDTools gives the
  same final Q-matrix with every seed, and so does flexpydcm: the true one. NPCDTools' `QR()`
  ignores its `gate` (always conjunctive) and stops when the summed RSS is unchanged over a
  sweep, which random ties can prevent; flexpydcm uses the gate of its `NPC` settings and stops
  after a sweep that changes no q-vector ([`tests/test_mcnpc_qr.py`](../tests/test_mcnpc_qr.py)). The ordering of the coded
  options and the weights of MC-NPC follow NPCDTools; the article was not available to check
  them against
- [`benchmarks/simulate_q_refinement.py`](../benchmarks/simulate_q_refinement.py): recovery of a Q-matrix with 4 of its 60 entries
  flipped at random (DINA data, 3 attributes, 20 items, 50 replications). At N = 100, 99.5% of
  the flipped entries are corrected, 99.96% of the others kept and the true Q-matrix returned
  in 96% of the replications; at N = 500 in all of them
