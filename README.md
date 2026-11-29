# flow_matching

Flow matching for Silver: the probability paths that carry a source sample to
a target sample, the time schedules that shape those paths, the training
objective that fits a velocity field to them, the velocity field itself, and the
numerical integration that turns a velocity field into samples.

Everything here is plain Silver on top of the dense numeric core
(`ndarray/ndarray.qs`) and the standard library's `math` module. There is no
tensor library, no automatic differentiation and no GPU code in this bundle:
the data are vectors of `float64`, the training objective is a value the
caller differentiates on its own, and the numerics run on the CPU.

## Ownership and layering

- **Layer:** neural-network methods (layer 4 of the architecture in
  `artificial/NOTE.md`). The bundle sits above the numerical foundations and
  below the workflows that train and sample a model.
- **Depends on:** `ndarray/ndarray.qs` (vector arithmetic, the random source,
  the shared size guard) and the Silver standard library (`math`).
- **Owns:** the time schedules, the affine probability path, the training
  objective, the velocity field, the numerical integration of that field, and
  the pairing of a source batch with a target batch.
- **Must not duplicate:** matrix and vector arithmetic, the random source, the
  inverse tangent and the size guard all come from `ndarray.qs`. A library
  that needs them imports them.
- **Must not contain:** a tensor type, a differentiation engine, an optimizer,
  a metric, a network architecture, or a client of any kind. The path and the
  objective work on vectors and know nothing about images, text or models.
- **Not implemented here:** the noise-injecting path family (a path whose
  sample is an interpolated mean plus a spread term), the discrete path family
  (a path over categorical states), the reverse integration that carries a
  log-likelihood, and the optimal one-to-one transport coupling. See
  "Known limitations".

## Modules

| Module | Source file | Responsibility |
| --- | --- | --- |
| `schedule` | `src/schedule.sr` | The time schedules: the interpolation coefficients and their derivatives, and the time recovered from a signal-to-noise ratio. |
| `probability_path` | `src/probability_path.sr` | The affine probability path: the sampled state, the conditional velocity, and the conversions between the target, noise and velocity parameterizations. |
| `velocity` | `src/velocity.sr` | The velocity field of a path: the conditional velocity of one source/target pair. |
| `objective` | `src/objective.sr` | The training objective: the velocity-matching loss, its batch form, and the training times. |
| `integration` | `src/integration.sr` | The numerical integration of a velocity field over a time grid: the Euler, midpoint and Heun steps. |
| `coupling` | `src/coupling.sr` | The pairing of a source batch with a target batch. |

## Public API

### `schedule`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `ScheduleKind` | `enum` | The schedules: `Linear`, `Polynomial`, `VariancePreserving`, `LinearVariancePreserving`, `Cosine`. |
| `ScheduleCoefficients` | `construct(float64 alpha, float64 sigma, float64 alphaDerivative, float64 sigmaDerivative)` | The coefficients of the path at one time: the weight of the target (`alpha`), the weight of the source (`sigma`), and the rate of change of each. |
| `ScheduleCoefficients.alpha` | `float64 alpha()` | The weight of the target sample. |
| `ScheduleCoefficients.sigma` | `float64 sigma()` | The weight of the source sample. |
| `ScheduleCoefficients.alphaDerivative` | `float64 alphaDerivative()` | The rate of change of the target weight with respect to time. |
| `ScheduleCoefficients.sigmaDerivative` | `float64 sigmaDerivative()` | The rate of change of the source weight with respect to time. |
| `ScheduleCoefficients.signalToNoiseRatio` | `float64 signalToNoiseRatio()` | The ratio `alpha / sigma`. |
| `TimeSchedule.linear` | `static TimeSchedule linear()` | The straight path: `alpha = t`, `sigma = 1 - t`. |
| `TimeSchedule.polynomial` | `static TimeSchedule polynomial(float64 degree)` | The polynomial path: `alpha = t^n`, `sigma = 1 - t^n`. The degree must be positive; a degree of zero or less is refused with an `ArgumentOutOfRangeException`. |
| `TimeSchedule.variancePreserving` | `static TimeSchedule variancePreserving(float64 betaMinimum, float64 betaMaximum)` | The variance-preserving path: the signal decays exponentially and the spread grows to fill the unit variance. The upper beta must be greater than the lower one. |
| `TimeSchedule.linearVariancePreserving` | `static TimeSchedule linearVariancePreserving()` | `alpha = t`, `sigma = sqrt(1 - t^2)`. |
| `TimeSchedule.cosine` | `static TimeSchedule cosine()` | The trigonometric path: `alpha = sin(pi t / 2)`, `sigma = cos(pi t / 2)`. |
| `TimeSchedule.kind` | `ScheduleKind kind()` | Which schedule this is. |
| `TimeSchedule.coefficients` | `ScheduleCoefficients coefficients(float64 time)` | The coefficients at one time. The time is expected in `[0, 1]`. |
| `TimeSchedule.timeFromSignalToNoise` | `float64 timeFromSignalToNoise(float64 ratio)` | The time whose signal-to-noise ratio is `ratio`. This is the inverse of `coefficients(time).signalToNoiseRatio()`. |

### `probability_path`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `PathSample` | `construct(float64[] source, float64[] target, float64 time, float64[] state, float64[] velocity)` | One sample of a path: the source and the target it was built from, the time, the state at that time, and the conditional velocity at that time. |
| `PathSample.source` | `float64[] source()` | The source sample. |
| `PathSample.target` | `float64[] target()` | The target sample. |
| `PathSample.time` | `float64 time()` | The time the sample was taken at. |
| `PathSample.state` | `float64[] state()` | The state at that time. |
| `PathSample.velocity` | `float64[] velocity()` | The conditional velocity at that time. |
| `AffinePath` | `construct(TimeSchedule schedule)` | The affine path `X_t = sigma(t) X_0 + alpha(t) X_1` under one schedule. |
| `AffinePath.linear` | `static AffinePath linear()` | The path under the linear schedule. |
| `AffinePath.withSchedule` | `static AffinePath withSchedule(TimeSchedule schedule)` | The path under a given schedule. |
| `AffinePath.timeSchedule` | `TimeSchedule timeSchedule()` | The schedule the path follows. |
| `AffinePath.sample` | `PathSample sample(float64[] source, float64[] target, float64 time)` | The state and the conditional velocity at one time. The source and the target must have the same number of components. |
| `AffinePath.sampleBatch` | `PathSample[] sampleBatch(float64[][] sources, float64[][] targets, float64[] times)` | One sample per entry. The three collections must hold the same number of entries. |
| `AffinePath.velocityFromTarget` | `float64[] velocityFromTarget(float64[] target, float64[] state, float64 time)` | The velocity of a path that is parameterized by its target. |
| `AffinePath.velocityFromNoise` | `float64[] velocityFromNoise(float64[] noise, float64[] state, float64 time)` | The velocity of a path that is parameterized by its noise. |
| `AffinePath.targetFromVelocity` | `float64[] targetFromVelocity(float64[] velocity, float64[] state, float64 time)` | The target of a path that is parameterized by its velocity. |
| `AffinePath.targetFromNoise` | `float64[] targetFromNoise(float64[] noise, float64[] state, float64 time)` | The target of a path that is parameterized by its noise. |
| `AffinePath.noiseFromVelocity` | `float64[] noiseFromVelocity(float64[] velocity, float64[] state, float64 time)` | The noise of a path that is parameterized by its velocity. |
| `AffinePath.noiseFromTarget` | `float64[] noiseFromTarget(float64[] target, float64[] state, float64 time)` | The noise of a path that is parameterized by its target. |

Every conversion is refused with the standard library's `ArgumentException`
where it is not defined: a conversion that divides by the signal weight is
undefined where that weight vanishes (the start of the path for most
schedules), and a conversion that divides by the path's direction is undefined
where the path has no direction. A batch whose three collections do not hold
the same number of entries is refused with a `LengthException`.

### `velocity`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `ConditionalVelocityField` | `construct(AffinePath path, float64[] source, float64[] target)` | The velocity field of one source/target pair under one path. |
| `ConditionalVelocityField.path` | `AffinePath path()` | The path the field follows. |
| `ConditionalVelocityField.source` | `float64[] source()` | The source sample of the pair. |
| `ConditionalVelocityField.target` | `float64[] target()` | The target sample of the pair. |
| `ConditionalVelocityField.velocity` | `float64[] velocity(float64[] state, float64 time)` | The conditional velocity at one time. The field of a single pair does not depend on the state; the state is part of the signature so that the field can stand where a model's velocity stands. |

### `objective`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `velocityMatchingLoss` | `float64 velocityMatchingLoss(float64[] predictedVelocity, float64[] expectedVelocity, float64 weight = 1.0)` | The mean squared difference between the predicted and the expected velocity, scaled by the weight. |
| `batchVelocityMatchingLoss` | `float64 batchVelocityMatchingLoss(float64[][] predictedVelocities, float64[][] expectedVelocities)` | The same loss over a batch: every component of every sample counts once. |
| `sampleTrainingTimes` | `float64[] sampleTrainingTimes(int count, RandomSource random)` | Training times drawn uniformly from `[0, 1)`. |

### `integration`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `IntegrationMethod` | `enum` | The integration methods: `Euler`, `Midpoint`, `Heun`. |
| `eulerStep` | `float64[] eulerStep(float64[] state, float64[] velocity, float64 stepSize)` | One Euler step: the state advanced by `stepSize` times the velocity. |
| `midpointState` | `float64[] midpointState(float64[] state, float64[] velocity, float64 stepSize)` | The midpoint of a step: the state advanced by half a step. |
| `endpointState` | `float64[] endpointState(float64[] state, float64[] velocity, float64 stepSize)` | The endpoint of a step: the state advanced by a whole step. |
| `midpointStep` | `float64[] midpointStep(float64[] state, float64[] velocityAtMidpoint, float64 stepSize)` | One midpoint step: the state advanced by `stepSize` times the velocity at the midpoint. |
| `heunStep` | `float64[] heunStep(float64[] state, float64[] velocityAtStart, float64[] velocityAtEnd, float64 stepSize)` | One Heun step: the state advanced by `stepSize` times the mean of the two velocities. |
| `integrateVelocityField` | `float64[][] integrateVelocityField(ConditionalVelocityField field, float64[] initialState, int stepCount, float64 startTime, float64 endTime, IntegrationMethod method)` | The states visited while integrating the field from `startTime` to `endTime` in `stepCount` steps. The first entry is the initial state; the last entry is the state at `endTime`. |

### `coupling`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `CouplingKind` | `enum` | The pairings: `Identity`, `NearestSource`. |
| `CoupledBatch` | `construct(float64[][] sources, float64[][] targets)` | A source batch paired with a target batch. The two batches are public properties. |
| `CoupledBatch.sources` | `float64[][] sources` | The paired source samples. |
| `CoupledBatch.targets` | `float64[][] targets` | The paired target samples. |
| `SourceTargetCoupling.identity` | `static SourceTargetCoupling identity()` | The pairing that keeps the order of the two batches. |
| `SourceTargetCoupling.nearestSource` | `static SourceTargetCoupling nearestSource()` | The pairing that gives every target its closest source. |
| `SourceTargetCoupling.kind` | `CouplingKind kind()` | Which pairing this is. |
| `SourceTargetCoupling.couple` | `CoupledBatch couple(float64[][] sources, float64[][] targets)` | The paired batches. The two batches must hold the same number of samples. |

## Build and test

The compiler is the bootstrap compiler in `silverc-rs`. The manifests live at
the project root, one per artifact: `flow_matching.srp` builds the bundle and
`flow_matching_checks.srp` builds the check program. A manifest may not name a
path outside its own project root, so every path in it is relative to this
folder and the numeric core bundle it depends on is vendored under `deps/`.

```powershell
# rebuild the shared numeric core and publish it into this project
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\ndarray\ndarray.srp"
Copy-Item "E:\silver\artificial\ndarray\ndarray.qs" "E:\silver\artificial\flow-matching\deps\ndarray.qs" -Force

# rebuild the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\flow-matching\flow_matching.srp"

# compile the check program against the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\flow-matching\flow_matching_checks.srp"

# run the checks
Set-Location "E:\silver\artificial\flow-matching\tests"; & ".\output\flow_matching_checks.exe"
```

The bundle must be rebuilt before the check program is compiled: the check
program consumes the packed bundle, not the sources.

The numeric core is vendored under `deps/`: a manifest may not name a path
outside its own project root, so `deps/ndarray.qs` is a copy of the bundle
built in `artificial/ndarray/`. The copy is refreshed by the build step
above; a stale copy links the old numeric core into the check program.

## Validation performed

`tests/flow_matching_checks.sr` is the check program. It prints every value it
computes and **refuses to finish** when an expectation is violated: the failing
expectation is printed and the program ends with a non-zero exit code. A run
that ends with exit code `0` therefore means every expectation held.

| Area | What is checked |
| --- | --- |
| Schedules | The coefficients and their rates at a fixed time for the linear, polynomial, variance-preserving, linear variance-preserving and cosine schedules, the endpoint values of the variance-preserving schedule, and the refusal of a polynomial degree of zero and of an upper beta below the lower one. |
| Schedule inversion | Each schedule recovers its own time from the signal-to-noise ratio of that time. |
| Path sampling | The state and the conditional velocity of one pair, the state of a second entry of a sampled batch, and the refusal of a batch whose times do not match its samples. |
| Parameterization | Each of the six conversions between the target, the noise and the velocity returns the value it is asked for, and a conversion that is undefined at the start of the path is refused. |
| Objective | The loss of an exact prediction, the loss of a prediction off by one, the weighted loss, the loss over a batch, and the range of the sampled training times. |
| Integration | The velocity field of a pair, the integrated end state under the Euler, midpoint and Heun methods, and one Euler step. |
| Coupling | The order kept by the identity pairing and the closest source taken by the nearest pairing. |
| Numeric core | The inverse tangent at five points, the vector primitives and a sampled noise vector. |

The numbers were also run under the interpreter and under the self-hosted
compiler, and all three engines agree on every value. The interpreter prints a
whole number with its fraction, so `10` reads `10.0` there; the values are the
same.

## Known limitations

- **No behavior can be injected into a library call.** Silver has no virtual
  dispatch and no first-class function values, so a library cannot call a
  model the caller owns. The integration therefore comes in two parts: the
  step functions (`eulerStep`, `midpointStep`, `heunStep`) and the predictors
  (`midpointState`, `endpointState`) are the numerics a caller drives with its
  own model, while `integrateVelocityField` integrates the one field this
  bundle owns - the conditional velocity of a path. A caller with a learned
  model writes its own loop over the step functions.
- **Vectors, not tensors.** A sample is a `float64[]`. There is no shape
  vector, no rank, no broadcasting and no strided access; a caller with
  image-shaped data flattens it, and the flattening is its own decision.
- **One path family.** The bundle implements the affine path, whose sample is
  a weighted sum of the source and the target. The family whose sample is an
  interpolated mean plus a spread term (with a noise term at every time), the
  family over categorical states, and the objective that belongs to the
  categorical family are not implemented here.
- **No reverse integration.** The reverse integration that carries a
  log-likelihood needs the gradient of the velocity field with respect to the
  state; there is no differentiation in this bundle.
- **The coupling is greedy.** The nearest-source pairing gives every target
  its closest source and may take the same source twice. The optimal one-to-one
  assignment is a different capability and belongs to the shared matching
  library; this bundle does not own it.
- **The schedule inversion needs a positive ratio.** A ratio of zero has no
  finite time for the schedules whose signal weight vanishes at the start of
  the path, and the result is not checked against that case.
- **A method result of an array of arrays cannot be indexed in the bootstrap
  compiler.** The compiler does not resolve the element kind of such a result,
  so `batch.sources()[0][0]` reads the element as a scalar. The
  `CoupledBatch` accessors are public properties for that reason, and
  `batch.sources[0][0]` reads correctly. The defect is recorded in
  `artificial/language gaps/nested_string_array_index.md`.
- **Printing a nested array is broken in the bootstrap compiler.** A
  `float64[][]` printed as a whole shows the addresses of its rows. Read the
  rows into a local and print those.

## Ownership notes and future work

- The time schedules, the path, the objective, the velocity field and the
  integration belong here. A library that needs a flow-matching path imports
  this bundle; it does not write its own path or its own integration.
- The vector arithmetic, the random source and the inverse tangent belong to
  `ndarray.qs`. This bundle imports them.
- The training objective here is the flow-matching objective - the regression
  of the predicted velocity on the conditional velocity. The generic squared
  error and the mean reduction are the shared numeric core's; a future shared
  loss library should own the generic objectives and leave the flow-matching
  one here.
- Capabilities that belong to this bundle and are not written yet: the
  noise-injecting path family, the categorical path family and its objective,
  the reverse integration, and the schedule change of a trained model (the
  transformation of a velocity field from one schedule to another).
