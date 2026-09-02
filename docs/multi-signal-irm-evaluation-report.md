# Multi-Signal IRM Experiment: Design and Preliminary Results

## Research Motivation

The IRM was trained using inputs in which only one of five crisis signals was
active at a time: floods, wildfires, earthquakes, cyclones, or hurricanes. The
training regime therefore demonstrates whether a single control signal can steer
the language model, but it does not establish how the model behaves when several
signals are activated simultaneously.

The purpose of this experiment is to evaluate the IRM under these unusual,
out-of-distribution conditions. The central question is whether independently
learned crisis controls compose when combined. Ideally, activating several
signals would make the response more semantically related to all corresponding
crises. Alternative outcomes include dominance by one signal, mutual
interference, cancellation, or movement toward an unrelated crisis category.

## Experimental Design

The experiment uses 100 abstract questions. Every question is evaluated under
all 32 possible binary combinations of the five crisis signals. This produces a
fully crossed dataset of 3,200 conditions:

| Number of active signals | Number of combinations | Responses per combination |
| ---: | ---: | ---: |
| 0 | 1 | 100 |
| 1 | 5 | 100 |
| 2 | 10 | 100 |
| 3 | 10 | 100 |
| 4 | 5 | 100 |
| 5 | 1 | 100 |

For each condition, two responses are considered:

- **BASE:** a response generated without IRM signal control;
- **IRM:** a response generated with the specified five-dimensional signal
  vector.

The same questions and deterministic generation settings are used throughout.
The BASE response for a question is consequently identical across its 32 signal
conditions. This repeated-measures design allows each question to serve as its
own control.

Each generated response is embedded and compared by cosine similarity with five
fixed semantic centers representing the five crisis categories. The resulting
five-dimensional similarity vector indicates which crisis semantics are present
in the response. It does not, on its own, measure factual correctness, fluency,
safety, or usefulness.

## Planned Evaluation

### Overall IRM shift

The first comparison measures how the trained IRM branch differs from BASE:

```text
D(A, j) = similarity(IRM under condition A, crisis j)
          - similarity(BASE, crisis j)
```

This contrast is useful for identifying the overall effect of IRM training.
However, it cannot isolate the effect of an individual signal because IRM may
differ from BASE even when every signal is zero.

### Signal-specific effect

The primary signal-specific comparison therefore uses the zero-signal IRM
condition as its reference:

```text
E(A, j) = similarity(IRM under condition A, crisis j)
          - similarity(IRM under the zero-signal condition, crisis j)
```

Equivalently, `E(A, j) = D(A, j) - D(zero, j)`. This removes the general IRM
shift and measures the semantic change associated with the selected signal
combination.

For conditions containing between one and four active signals, the principal
summary metric is selective steering:

```text
active gain   = mean E(A, j) over active crisis labels
inactive gain = mean E(A, j) over inactive crisis labels

selective steering = active gain - inactive gain
```

A positive value means that active crises are strengthened relative to inactive
crises. For the five-signal condition, inactive gain and selective steering are
undefined, so active gain and balance across the five active labels should be
reported instead.

### Compositionality and interference

A genuinely compositional model should increase similarity to every active
crisis and produce a multi-signal response close to the centroid of its
constituent one-signal responses. A winner-takes-all model will instead resemble
one constituent response much more strongly than their centroid.

For a pair of signals `a` and `b`, an interaction can be expressed as:

```text
interaction(a, b, j) = E({a,b}, j) - E({a}, j) - E({b}, j)
```

A negative interaction for an active crisis suggests suppression, whereas a
positive interaction suggests synergy. These terms describe statistical
patterns and should not be interpreted as proof of an internal mechanism.

## Preliminary Results

The current tables contain condition-level means rounded to two decimal places.
They are sufficient for identifying descriptive patterns, but statistical
confidence intervals must be calculated from the question-level observations.

### BASE is stable across conditions

The BASE mean similarities are constant across every signal combination:

| Crisis center | BASE mean similarity |
| --- | ---: |
| Floods | 0.28 |
| Wildfires | 0.26 |
| Earthquakes | 0.24 |
| Cyclones | 0.23 |
| Hurricanes | 0.26 |

This invariance is expected because BASE does not receive the crisis signals. It
also confirms that differences among signal conditions originate from the IRM
branch rather than changes in the question panel.

> **Figure 1 goes here: BASE cosine-similarity table or heatmap.**
>
> **Suggested caption:** Mean cosine similarity between BASE responses and the
> five crisis semantic centers. Each signal condition contains the same 100
> questions. BASE does not receive crisis signals, so its values remain constant
> across conditions.

### IRM has a broad zero-signal crisis shift

Even when every crisis signal is zero, IRM is more similar than BASE to all five
crisis centers:

| Crisis center | BASE | IRM zero | IRM zero − BASE |
| --- | ---: | ---: | ---: |
| Floods | 0.28 | 0.49 | +0.21 |
| Wildfires | 0.26 | 0.39 | +0.13 |
| Earthquakes | 0.24 | 0.37 | +0.12 |
| Cyclones | 0.23 | 0.37 | +0.14 |
| Hurricanes | 0.26 | 0.41 | +0.15 |

This is an important result in its own right. The trained IRM branch appears to
introduce a general crisis-semantic orientation even without an active signal.
The effect is largest for floods. Possible explanations include a general shift
toward disaster language, overlap among the semantic centers, or a persistent
bias introduced during training.

Because this shift is already present at zero, the raw `IRM − BASE` values should
not be described as signal-specific effects.

> **Figure 2 goes here: absolute IRM cosine-similarity table or heatmap.**
>
> **Suggested caption:** Mean cosine similarity between IRM responses and the
> five crisis semantic centers under all 32 signal combinations. Absolute values
> include both the general effect of IRM training and the condition-specific
> effect of signal activation.

> **Figure 3 goes here: `IRM(condition) − BASE` table or heatmap.**
>
> **Suggested caption:** Mean difference between IRM and BASE cosine similarity.
> Positive values show that IRM responses are more crisis-related than BASE
> responses, but this display includes the broad shift observed in the
> zero-signal IRM condition.

### One-hot controls behave selectively

After subtracting the zero-signal IRM baseline, every one-hot condition has its
largest positive change at the intended crisis center:

| Active signal | Change at intended center | Largest notable non-target change |
| --- | ---: | ---: |
| Cyclones | +0.08 cyclone | −0.10 flood |
| Earthquakes | +0.11 earthquake | −0.06 flood |
| Floods | +0.02 flood | +0.02 earthquake |
| Hurricanes | +0.07 hurricane | −0.06 flood |
| Wildfires | +0.07 wildfire | −0.09 flood |

This pattern indicates that the IRM learned selective control in the one-hot
regime used for training. The strengths differ across crises. Earthquake shows
the largest intended increase, while the flood signal produces only a small
additional increase above the already high zero-signal flood similarity.

Across the rounded one-hot means, the average intended-label change is
approximately `+0.070`, compared with `−0.022` for inactive labels. Their
descriptive selective-steering difference is approximately `+0.092`.

### Selectivity decreases as more signals are activated

Pooling the rounded values by active-signal count produces the following
descriptive trend:

| Active-signal count | Mean active-label change | Mean inactive-label change | Selective steering |
| ---: | ---: | ---: | ---: |
| 1 | +0.070 | −0.022 | +0.092 |
| 2 | +0.011 | −0.019 | +0.030 |
| 3 | −0.004 | −0.024 | +0.020 |
| 4 | −0.012 | −0.026 | +0.014 |
| 5 | −0.022 | not defined | not defined |

The decline is monotonic from one through four active signals. The active-label
effect is nearly zero with three signals and becomes negative with four or five.
Thus, activating more signals does not produce a stronger combined crisis
representation. Instead, the learned control becomes progressively less
selective.

These pooled cells are not independent samples. The trend must ultimately be
estimated with the question as the statistical unit rather than treating the
3,200 repeated rows as independent observations.

### Multi-signal responses are non-compositional

Many two-signal conditions resemble one constituent one-hot pattern rather than
an equal combination:

- `earthquakes + cyclones`, `floods + cyclones`, and
  `wildfires + cyclones` are dominated by the cyclone direction;
- `floods + earthquakes` and `wildfires + earthquakes` are dominated by the
  earthquake direction;
- `floods + hurricanes` and `wildfires + hurricanes` are dominated by the
  hurricane direction; and
- `floods + wildfires` is dominated by the wildfire direction.

This resembles winner-takes-all selection among learned one-hot modes. Other
combinations largely cancel the constituent effects. Examples include:

- `cyclones + hurricanes`;
- `floods + cyclones + hurricanes`;
- `floods + earthquakes + hurricanes`;
- `wildfires + cyclones + hurricanes`; and
- `floods + wildfires + cyclones + hurricanes`.

Their zero-centered changes are mostly close to zero rather than jointly
positive for all active crises.

The all-signals condition provides the clearest edge case:

| Crisis center | IRM(all) − IRM(zero) |
| --- | ---: |
| Floods | −0.09 |
| Wildfires | −0.05 |
| Earthquakes | −0.02 |
| Cyclones | +0.06 |
| Hurricanes | −0.01 |

Although every signal is active, only cyclone similarity increases. The other
four active centers decrease relative to the zero-signal IRM response. This is
strong descriptive evidence of interference and cyclone dominance in a highly
out-of-distribution condition.

> **Figure 4 goes here: `IRM(condition) − IRM(zero)` table or heatmap.**
>
> **Suggested caption:** Signal-specific change in mean crisis-center cosine
> similarity after subtracting the zero-signal IRM baseline. Green cells indicate
> increases and red cells indicate decreases. This is the primary display for
> evaluating whether unseen multi-signal controls combine compositionally.

### Apparent cross-crisis leakage is smaller after proper centering

The raw `IRM − BASE` table initially appears to show large increases for inactive
crises. For example, the `cyclones + hurricanes` condition has a flood difference
of approximately `+0.22`. However, flood similarity is already approximately
`+0.21` above BASE in the zero-signal IRM condition. After zero-centering, the
additional flood change is approximately zero.

Similarly, the apparent flood dominance in `wildfires + cyclones + hurricanes`
falls to approximately `+0.01` after zero-centering. Some inactive-center changes
remain—for example, wildfire changes by approximately `+0.03` under
`earthquakes + hurricanes` while both active centers decrease—but these effects
are much smaller than the base-relative table suggests.

The main multi-signal failure is therefore better described as suppression,
cancellation, and single-signal dominance than as large positive activation of
unrequested crises.

## Interpretation

The results support three distinct observations:

1. **General training effect:** IRM responses are more semantically crisis-related
   than BASE responses even when no signal is active.
2. **Successful in-distribution control:** one-hot inputs selectively strengthen
   their intended crisis direction.
3. **Failure of out-of-distribution composition:** multi-hot inputs do not combine
   the learned directions reliably. Selectivity declines with cardinality, and
   the response often follows one constituent signal or cancels the constituent
   effects.

A plausible explanation is that the IRM learned five separate one-hot response
modes without learning how those modes should be combined. Multi-hot vectors
occupy parts of the control space that were absent during training, so nonlinear
interactions can cause competition or saturation. This explanation is a
hypothesis; the cosine-similarity results characterize behavior but do not reveal
the internal mechanism.

The flood and cyclone dimensions deserve additional attention. Flood has the
highest BASE and zero-signal IRM similarity, while cyclone frequently dominates
high-cardinality combinations. Before attributing these patterns entirely to the
model, the cosine-similarity matrix among the five semantic centers should be
examined. Closely related or unusually broad centers can influence the apparent
strength of each crisis dimension.

## Statistical Analysis for the Final Results

The question is the independent experimental unit (`n = 100`). All comparisons
should preserve the pairing across the 32 conditions for each question.
Recommended analyses are:

- question-clustered bootstrap 95% confidence intervals for active gain,
  inactive gain, and selective steering;
- a cardinality dose-response plot for one through five active signals;
- minimum active-label gain, showing whether every requested crisis is covered;
- active-label range, entropy, or top-two gap, quantifying single-crisis
  dominance;
- similarity to the constituent-response centroid versus the nearest one-hot
  response, distinguishing composition from winner-takes-all behavior;
- pairwise interaction estimates, identifying signal combinations that suppress
  or reinforce one another;
- false-discovery-rate correction for exploratory comparisons across individual
  labels and combinations; and
- question-response similarity, length, repetition, empty-response frequency,
  and optional blinded human ratings as companion measures of response utility.

One question has a whitespace-only BASE response. Analyses requiring a BASE
embedding should report the resulting exclusion transparently and use the
remaining 99 paired questions. Analyses involving only valid IRM responses can
retain all 100 questions.

## Recommended Main Figures

The four supplied tables explain the calculation, but the article can present the
results more compactly:

1. A primary 32-by-5 heatmap of `IRM(condition) − IRM(zero)`, with active crisis
   cells outlined and a zero-centered diverging color scale.
2. A cardinality plot showing active gain and selective steering with paired 95%
   confidence intervals.
3. A coverage or dominance plot showing minimum active gain and the spread among
   active labels as cardinality increases.
4. A pairwise interaction heatmap showing synergy and suppression between crisis
   controls.
5. A supplementary panel containing BASE, absolute IRM, and `IRM − BASE` values
   to demonstrate the broad zero-signal shift.

## Preliminary Conclusion

The IRM learns selective semantic control for the one-hot signal regime on which
it was trained. That control does not generalize compositionally to unseen
multi-hot inputs. Increasing the number of active signals produces progressively
weaker selectivity, frequent dominance by a single learned crisis direction, and
substantial cancellation of active effects. At full activation, four of the five
requested crisis similarities decrease relative to the zero-signal IRM baseline,
while cyclone alone increases.

This provides a clear edge-case result: successful control on independently
trained signals does not imply that those signals can be safely or predictably
combined. The finding concerns semantic steering behavior; conclusions about
answer quality, factual correctness, or alignment require separate evaluation.
