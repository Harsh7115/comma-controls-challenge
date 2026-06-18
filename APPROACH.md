# Controls Challenge — Approach

My solution to the comma controls challenge, plus notes on what I tried and what I'd do next.

## Controller: feedforward + CMA-ES-tuned gains

The baseline PID reacts only to the current tracking error and discards the
`future_plan` the simulator provides for free. My controller (`controllers/ff_lookahead.py`)
keeps a PID core for residual error but adds a feedforward term that anticipates
the *trend* of the target trajectory a few steps ahead, which reduces tracking
lag without inflating the jerk half of the cost.

The bigger idea is in how the gains are chosen. Rather than hand-tuning, I wrote
a CMA-ES tuner (`tune.py`) that searches the gains (P, I, D, feedforward gain,
lookahead) directly against the simulator's real cost, averaged over a set of
segments. This treats controller design as the optimization problem it actually
is. Notably, the tuner discovered a *positive* derivative gain for this sim —
the opposite sign from the stock PID — which hand-tuning would not have found.

The tuned controller beats the PID baseline on the full segment set.

### Reproduce

\`\`\`
python tune.py --num_segs 100 --iters 20          # search gains
python tinyphysics.py --model_path ./models/tinyphysics.onnx \
  --data_path ./data --num_segs 100 --controller ff_lookahead   # evaluate
\`\`\`

Gains are read from the \`CTRL_GAINS\` env var if set (used by the tuner),
otherwise from the defaults at the top of the controller.

## What I tried next: model-predictive control

The clear path to a top-tier score is MPC: at each step, use the tinyphysics
model itself as the forward model, search over candidate steering sequences, and
apply the first action of the best one. I prototyped this. Two things broke my
first pass, both of which I can now name precisely:

1. **Insufficient penalty on steering rate.** Working automotive MPC cost
   functions weight the actuator and its rate of change heavily (often the
   largest weights in the cost). Mine weighted tracking almost exclusively, so
   the optimizer chose wild, jerky actions that the real model then punished.
2. **Model-context seeding.** The tinyphysics model is autoregressive and
   stochastic (it samples from a softmax at temperature 0.8). My planner rolled
   it forward from a context seeded with unrealistic action history, so the
   predictions it optimized against were unreliable. The fix is to plan against
   the model's *expected* output (which I implemented) and to warm-start the
   action context from realistic recent steering.

The fix is well-defined; the constraint was iteration speed (each rollout calls
the neural model many times per step). With more compute headroom I'd finish the
MPC and re-tune its cost weights with the same CMA-ES harness.

## Files

- \`controllers/ff_lookahead.py\` — the submitted controller
- \`tune.py\` — CMA-ES gain tuner
