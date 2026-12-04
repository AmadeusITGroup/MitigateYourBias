# Metrics

This page describes what the code in `src/mitigate_your_bias/metrics.py` and `criteria.py` computes. It does not go beyond that.

Metrics are computed per group, where a group is one combination of the protected attribute values (for example `sex=female & age_group=25-40`). Each metric below is the gap between the best and the worst group unless the description says otherwise. Per-group rates are also reported with Wilson 95% confidence intervals.

## Metrics, thresholds and article links

| Metric | What it computes | Default threshold | Source | Linked articles |
|---|---|---|---|---|
| `selection_rate` | Share of positive predictions in each group. | none | Dwork et al. 2012, arXiv:1104.3913 | Art. 10(2)(f) |
| `demographic_parity_difference` | Highest minus lowest selection rate. | at most 0.1 | Dwork et al. 2012, arXiv:1104.3913 | Art. 10(2)(f) |
| `disparate_impact_ratio` | Lowest selection rate divided by the selection rate of the reference group (the group with the highest rate unless one is given). | at least 0.8 | Feldman et al. 2015, arXiv:1412.3756 | Art. 10(2)(f) |
| `equal_opportunity_difference` | Highest minus lowest true-positive rate. | at most 0.1 | Hardt et al. 2016, arXiv:1610.02413 | Art. 10(2)(f), Art. 15(3) |
| `equalized_odds_difference` | The larger of the true-positive-rate gap and the false-positive-rate gap. | at most 0.1 | Hardt et al. 2016, arXiv:1610.02413 | Art. 10(2)(f), Art. 15(3) |
| `average_odds_difference` | Half the sum of the false-positive-rate gap and the true-positive-rate gap between a group and the reference group. For more than two groups, the group with the largest absolute value is reported. The sign is kept. | magnitude at most 0.1 | Hardt et al. 2016, as implemented in AIF360 (Bellamy et al. 2018, arXiv:1810.01943) | Art. 10(2)(f), Art. 15(3) |
| `predictive_parity_difference` | Highest minus lowest precision (positive predictive value). | at most 0.1 | Chouldechova 2017, arXiv:1703.00056 | Art. 10(2)(f), Art. 15(3) |
| `accuracy_difference` | Highest minus lowest accuracy. | at most 0.1 | Mitchell et al. 2019, arXiv:1810.03993 (disaggregated evaluation) | Art. 10(2)(f), Art. 15(3) |
| `calibration_difference` | Highest minus lowest value of (selection rate minus observed positive rate) across groups. | at most 0.1 | none | Art. 10(2)(f) |

`calibration_difference` is a coarse check that compares the predicted and the observed positive rate in each group. It is not calibration in the sense of Kleinberg et al. 2016 (arXiv:1609.05807), which concerns predicted probabilities. The name is kept so that existing evidence files stay readable.

## About the thresholds

The default thresholds are values chosen by this tool. They are not legal limits, and the EU AI Act does not define thresholds for any fairness metric. The 0.8 for the disparate impact ratio comes from the US four-fifths rule in the Uniform Guidelines on Employee Selection Procedures (29 CFR 1607.4(D)), which is not EU law. The 0.1 values are rules of thumb with no legal source. Pass your own values through the `thresholds` argument of `detect_bias` or `evaluate_thresholds` if your context calls for something else.

## About the article links

The Act does not name any fairness metric. The links in the table are the authors' reading of where a metric can inform an obligation:

- Article 10(2)(f) asks for an examination of the data in view of possible biases, and any group gap can feed that examination.
- Article 15(3) asks for the accuracy metrics of a high-risk system to be declared in the instructions for use. Per-group accuracy and error rates can inform which metrics to declare.
- Article 10(2)(g) asks for measures to detect, prevent and mitigate possible biases. The record of the mitigation (method, before and after values) relates to it, so it is described in the report rather than attached to a single metric.

Please read the official text of Regulation (EU) 2024/1689 on [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) and treat the links as a starting point for your own mapping.

## How the criterion is chosen

`recommend_criterion` asks a few questions in this order and stops at the first match:

1. If the context text mentions a quota, representation or equal selection, the criterion is demographic parity. This is a policy input from the organisation, not a general legal rule.
2. If base rates do not differ across groups, the criterion is demographic parity.
3. If the harm is a difference in quality of service, the criterion is equalized odds.
4. Otherwise, for decisions that place a burden on people (`punitive`) it is equalized odds, and for decisions that grant a benefit (`assistive`) it is equal opportunity.

Choosing a criterion is a policy decision. The tool records its reasoning so that the choice can be reviewed.

## Mitigation methods

- Reweighing (Kamiran and Calders 2012, Knowledge and Information Systems 33(1)) gives each training row a weight so that group and outcome are independent, then refits the model. It is used for demographic parity.
- Group thresholds are a simplified version of the post-processing idea of Hardt et al. 2016. One score threshold is chosen per group so that true-positive rates match the overall rate at 0.5. It is used for equal opportunity and equalized odds. For equalized odds only the true-positive rates are matched, and false-positive rates are reported but not targeted.

## Limits

- Values are computed on the rows you provide, without a held-out split.
- The mitigation is applied to a small logistic regression trained on the numeric columns, not to your own model. When you supply predictions, the "before" values describe your model and the "after" values describe the logistic regression, so the accuracy change combines the effect of the mitigation with the change of model.
- The fingerprint in the report covers predictions, outcomes and group labels, not the feature columns.
- Article 10 concerns the data sets used to train, validate and test a system, and Article 15 concerns the whole lifecycle, including feedback loops. A measurement of one table at one point in time covers neither fully.
