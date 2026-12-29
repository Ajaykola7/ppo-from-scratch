# ppo-from-scratch

Reinforcement learning for control, with nothing taken on trust: proximal policy optimisation written from scratch
in PyTorch, two control tasks simulated in NumPy, every part of the method switched off in turn to see what it is
worth, and hand-written controllers to say what the learned ones amount to.

On a pendulum that has to be swung up and balanced, the full method reaches a return of -143 on all five seeds,
level with a hand-written energy controller at -142. Most of its parts are not optional. Without scaled rewards,
or with one pass over each batch, it learns nothing in the same 500,000 steps. Treating the end of the clock as a
failure, an easy mistake to make, leaves it at -700. On a quadrotor that must fly to a point and hover, a learned
policy that is never told the craft's mass still lands 95% or more of flights within 10 cm when the mass is 30%
off, where a hand-written controller without an integral term lands none. The same controller with an integral
term lands all of them within 1 mm, which the learned policy, having no memory, cannot match.

## Results

![Learning curves on the pendulum with one part changed; the return of the finished policy for each change; share
of quadrotor flights that arrive, and how far off they settle, against the craft's true mass](docs/overview.png)

**Pendulum: one part changed at a time.** 500,000 steps of experience, five seeds each. The return is that of the
finished policy without its exploration noise, over 500 episodes; 0 would be a rod that starts and stays upright.

| What is changed | Return: mean of 5 seeds | Lowest and highest seed |
|---|---|---|
| Nothing: the full method | **-143** | -149 to -140 |
| Observations not scaled | -147 | -150 to -146 |
| Plain returns for advantages (trace 1) | -171 | -189 to -152 |
| Advantages not scaled | -332 | -592 to -174 |
| No clipping | -510 | -938 to -177 |
| Time limit treated as failure | -700 | -796 to -440 |
| One-step advantages (trace 0) | -947 | -1,582 to -256 |
| Rewards not scaled | -1,061 | -1,167 to -1,013 |
| One pass over each batch | -1,264 | -1,286 to -1,238 |
| *Hand-written swing-up controller* | *-142* | |
| *Random torques* | *-1,200* | |

**Quadrotor: a mass nobody told the controller.** Policies trained for 1,000,000 steps, five seeds each; 500
flights at each true mass. A flight arrives if it ends within 10 cm of the target without tipping over or flying
away. Share of flights that arrive:

| True mass, times the nominal | 0.6 | 0.7 | 0.85 | 1.0 | 1.15 | 1.3 | 1.4 |
|---|---|---|---|---|---|---|---|
| Learned at the nominal mass | 83.4% | 95.0% | 99.9% | 99.8% | 99.5% | 98.4% | 96.6% |
| Learned across masses 0.7 to 1.3 | 100% | 100% | 100% | 100% | 99.8% | 98.6% | 96.4% |
| Hand-written, no integral term | 0% | 0% | 0% | 100% | 0% | 0% | 0% |
| Hand-written, with an integral term | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

Median distance from the target at the end of the flight, in centimetres:

| True mass, times the nominal | 0.6 | 0.7 | 0.85 | 1.0 | 1.15 | 1.3 | 1.4 |
|---|---|---|---|---|---|---|---|
| Learned at the nominal mass | 8.3 | 7.1 | 5.5 | 3.1 | 2.8 | 3.0 | 3.3 |
| Learned across masses 0.7 to 1.3 | 4.7 | 3.1 | 1.9 | 1.0 | 1.2 | 1.6 | 2.1 |
| Hand-written, no integral term | 32.7 | 24.5 | 12.3 | 0.0 | 12.3 | 24.5 | 32.7 |
| Hand-written, with an integral term | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.1 | 0.1 |

- **It matches the hand-written controller, at a price.** -143 against -142. The hand-written one is twenty lines
  and needs no experience; the learned one needed 500,000 steps, which is nearly seven hours of pendulum time.
- **Scaled rewards and several passes are what make it learn at all.** A pendulum's reward is as low as -16 a step,
  so its returns are in the hundreds, and a critic asked to predict numbers that size from a cold start swamps
  everything else. With one pass over each batch the method is close to plain actor-critic, and 61 updates are
  far too few.
- **Clipping is what allows the several passes.** Without it the policy is free to move a long way on stale data:
  the seeds end anywhere from -938 to -177.
- **The clock running out is not a failure.** A pendulum episode always ends after 200 steps, whatever the rod is
  doing. If that is recorded as an ending with nothing after it, the critic learns that every state is worth
  little near the end, and the policy ends at -700. The fix is one line: add the critic's own estimate of what was
  still to come.
- **The trace of the advantage estimate matters at one end.** One-step advantages lean entirely on a critic that
  is wrong early on, and reach -947. Plain returns are noisier and reach -171. The usual 0.95 gets -143.
- **Scaling the observations changed nothing here,** -147 against -143: what this task shows the policy is already
  between -8 and 8.
- **A learned policy stands up to a mass it was not told about.** It sees position, tilt and speeds, never the
  mass, and has no memory. Trained at one mass it still settles within 3 to 8 cm when the craft is 40% lighter
  or heavier. The plain hand-written controller, which trusts the nominal mass, hangs 12 to 33 cm off.
- **Training across masses helps where the first policy was weakest.** At 0.6 times the nominal mass, arrivals go
  from 83.4% (and 17.4% on the worst seed) to 100%, and the policy settles closer everywhere, 1.0 cm against 3.1
  at the nominal mass.
- **Neither matches an integral term.** A controller that sums its height error removes the offset entirely: 1 mm
  or less at every mass. A policy without memory can only push harder the further off it is, so some offset is
  always left. And at 1.4 times the mass 3.4% to 3.6% of the learned policies' flights fail outright, where the
  hand-written controllers lose none.

The whole study took 2.5 minutes on a laptop, six runs at a time on the CPU.

## How it works

1. **The tasks** ([`ppo/envs.py`](ppo/envs.py)) are simulated for many copies at once as NumPy arrays. A step
   returns which copies failed and, separately, which ran out of time, with the observation each ended on.
   - *Pendulum*: a rod on a motor too weak to lift it, the same as Gymnasium's Pendulum-v1.
   - *Quadrotor*: a craft seen from the side with two rotors. Its true mass is drawn at the start of every flight
     and is not among the seven numbers the controller sees.
2. **The policy** ([`ppo/agent.py`](ppo/agent.py)) is two small networks: an actor that gives the mean of a
   Gaussian over actions, with one learned spread per action, and a critic that predicts the return.
3. **One update.** 64 copies run for 128 steps. For every step the advantage, how much better it turned out than
   the critic expected, is worked out by generalised advantage estimation (Schulman et al., 2016). Then ten passes
   of mini-batch gradient steps raise the probability of the actions with positive advantage, with the ratio of
   new to old probability clipped to between 0.8 and 1.2 (Schulman et al., 2017).
4. **The parts around it,** each behind a switch in `Settings`: running scaling of observations; rewards divided
   by the running spread of the discounted return; advantages standardised in each mini-batch; the learning rate
   falling to zero; orthogonal starting weights; gradients clipped; and the critic's estimate added when the clock
   runs out.
5. **The hand-written controllers** ([`ppo/baselines.py`](ppo/baselines.py)). For the pendulum: pump energy in
   step with the swing until the rod can reach the top, then a spring and damper (Astrom and Furuta, 2000). For
   the quadrotor: an outer loop from position error to tilt and thrust and an inner loop on tilt, with or without
   an integral of the height error.

## Limits

- **Two small tasks with the state given.** No images, no contact, at most seven numbers in and two out.
- **One set of settings.** Each part was switched off with the others left at their usual values, on one task. A
  part that changed nothing here, such as scaling observations, can matter a great deal elsewhere.
- **The same budget for every variant.** Some of the crippled variants were still improving at 500,000 steps.
- **Five seeds,** and wide ranges where a variant is unstable.
- **The hand-written controllers were tuned by hand in a few minutes,** not optimised.
- **Simulation only.** The quadrotor's mass is the one thing varied; motors, delays and wind are not.

## Run it

Python 3.9 or later. Nothing to download.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 run_study.py               # everything above; about 3 minutes with six runs at a time
python3 run_study.py --quick       # two seeds and shorter runs; under a minute
python3 scripts/plot.py
```

## Tests

24 tests. The pendulum: what it shows; its reward and one step of motion; the top being balanced and the motor too
weak to lift; clipped actions and wrapped angles; an episode of 200 steps that starts again. The quadrotor:
hovering on zero action; a heavier craft sinking; tilt from unequal thrust and sideways motion from tilt; thrust
limits; flying away or tipping over ending the episode; masses drawn from their range and hidden from the
controller. Learning: running statistics; advantages against their definition, at trace 1 and 0, and across the
end of an episode; the policy's shapes and quiet start; the policy as a controller without noise; learning to
hover; judging each copy once. Baselines: the swing-up ending upright; the integral term carrying a wrong mass. The
study: every variant changing a real setting; the summaries; the hover scores.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The method is from Schulman, Wolski, Dhariwal, Radford and Klimov, "Proximal Policy
Optimization Algorithms" (2017).
