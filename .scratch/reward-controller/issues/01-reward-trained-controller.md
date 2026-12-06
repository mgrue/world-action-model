# A reward-trained controller, no expert

Labels: wayfinder:prototype
Status: open
Assignee:
Blocked by:
Parent: none yet (standalone idea; chart a map if it grows past this ticket)

## Question

Can a small controller learn to drive the Track from **reward alone**, with no expert demonstrations, the way the controller C in Ha & Schmidhuber's "World Models" (2018, <https://worldmodels.github.io/>) learns CarRacing? And how does it compare with the clean Expert and `wam-v1` on the Step 9 gates?

Prediction to test: it passes **crashes**, **laps** and **Instruction followed**, and fails **`any` balance**. Maximising reward picks one branch for `any` and always takes it, because nothing rewards variety. That would show, from the other side, why the project imitates a two-branch expert with flow matching.

## Background

In "World Models", the random rollouts train only V (VAE) and M (MDN-RNN). Driving comes from C, a linear controller of 867 parameters on [z, h], optimised by CMA-ES on reward in the real environment (CarRacing 906 ± 21). This ticket is the C part only, on top of `vae-v1`, in the real simulator. Training C inside a learned dynamics model ("dreaming") is a later, separate ticket: it first needs an action-conditioned model p(z′ | z, a), which the project doesn't have (`wam-v1` generates its own actions together with the future Frames, so it can't be asked about a given action).

## Design sketch (to settle while prototyping)

- **Inputs, the same as `wam-v1`'s:** the current Frame through frozen `vae-v1` (8 × 8 × 16 Latent, per-channel normalised), the State (needed for speed: a single Frame can't show it) and the Instruction (one-hot `outer` / `inner` / `any`).
- **Controller:** linear from these inputs to (steer, throttle), squashed by tanh: ≈ 1024 + 4 + 3 inputs × 2 outputs ≈ 2.1 k parameters, the same order as World Models' 867. A fallback if CMA-ES struggles at that size: a fixed random projection of the Latent to ≈ 64 numbers first.
- **Optimiser:** CMA-ES (the `cma` package would be a new dependency) or a plain numpy evolution strategy (OpenAI-ES). Population ≈ 32–64, each candidate scored on a few episodes with fixed seeds per generation.
- **Reward, per Tick:** Station progress in the episode Direction (metres), minus a Crash penalty that ends the episode, minus a penalty for a Passage on the wrong branch under `outer` / `inner`. With `any`, progress only. No reward for matching the expert.
- **Episodes:** `CarEnv.reset` start rule (random Station on either Route, offset, heading and speed), colour jitter as in the dataset. Short episodes (≈ 300 Ticks) to train, the Step 9 900-Tick episodes to score.
- **Evaluation:** wrap the controller as a `Driver` (`wam/drive.py` protocol) and run `wam.closedloop` on `dev` while tuning and once on `gate` for the verdict, unchanged. Report next to the Expert and `wam-v1` (30.8 % crashes, 3.36 laps, followed 99.2 %, balance 0.50).
- **Budget, to measure first:** Frames/s of render + `vae-v1` encode + controller in a batched episode loop on MPS. That sets how many generations fit in an evening. Measure before choosing population and episode count.

## Check

A gate table on the `gate` set for the reward-trained controller next to the Expert and `wam-v1`, the learning curve (best and mean reward per generation), the wall-clock cost, and a sentence on whether the prediction held, in particular which branch `any` collapses onto and how often. If it can't learn to drive at all within a reasonable budget, document that failure with the learning curve.

## Out of scope

- An action-conditioned dynamics model and training C in the dream: a follow-up ticket once this one shows the controller works in the real simulator.
- Random or noisy driving data for `wam-v2` (DART / DAgger): the planned Step 9 follow-up, a separate piece of work.
- Rewards that encourage variety for `any` (e.g. entropy bonuses): only if the prediction holds and the result is interesting enough to follow up.

## Comments
