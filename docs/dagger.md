# DAgger for the toy car, in plain words

How we teach the world action model (WAM) to steer back when it drifts, and why copying a perfect driver isn't enough.
Code: `src/wam/dagger.py` (rounds and labels), `src/wam/vast.py` (the rented GPU), `wam.policy train --dagger`.
Ticket: "DAgger on sup16" on the world v2 WAM gap map.

## The problem: a student who only ever watched a perfect driver

The WAM learns to drive by copying the **Expert**, a scripted driver that knows the track exactly. Every training
example is a moment from one of the Expert's drives: what the camera showed, and what the Expert did next.

The Expert almost never makes mistakes, so the car in the training data is almost always on the line. The WAM
therefore sees thousands of examples of "on the line, keep going" and very few of "half a metre off the line, pointing
outwards, steer back now".

When the WAM drives itself, it makes small errors. Each error puts the car somewhere slightly unfamiliar, where it has
less to go on, so the next error is a bit bigger. The errors compound until the car leaves the road. This is the
classic weakness of learning by imitation (it's called *covariate shift*: the situations at test time drift away from
the situations in training).

Our numbers show exactly this. The best WAM so far (the bigger network at 64k steps) crashes in 77.5 % of the `gate`
episodes. Its **correction reflex**, the correlation between how far off the line it is and how hard it steers back, is
−0.17. The Expert's is −0.51. Bigger networks and longer training made the WAM drive the line better, but the
reflex barely moved: the data never taught it.

## The idea of DAgger

DAgger ("Dataset Aggregation", Ross, Gordon and Bagnell, 2011) fixes the data, not the model:

> Let the student drive. Wherever the student ends up, ask the teacher what *they* would do from there.
> Add those answers to the training data and train again. Repeat.

A driving instructor works the same way. The learner drives; when the car drifts, the instructor says "steer left a
bit now". The learner collects advice exactly in the situations the learner gets into, including the bad ones the
instructor would never have got into alone.

In our simulator the "teacher" costs nothing: the Expert can be asked about any position of the car, instantly, as
often as we like.

## One round, step by step

1. **The WAM drives.** 240 fresh episodes, on tracks and with looks it has never seen, but of the same kind as its
   training data (never the `dev` or `gate` test sets). It drives with its own judgement, mistakes included, until it
   crashes or finishes 900 Ticks (90 s).
2. **We keep the savable moments.** For every Tick of every drive we ask: could the Expert still save the car from
   here? (The Expert drives 3 s from that exact position, in the simulator; if it neither crashes nor ends up more than
   2.5 m off the road, the moment counts as *recoverable*.) The last moments before a crash, where nothing could help,
   are dropped. Everything else stays, especially the drifted, wonky moments the Expert's own data never contains.
3. **The Expert labels each kept moment.** From that exact position the Expert drives the next 16 Ticks (1.6 s)
   cleanly. Its 16 steering and throttle values become the **answer** the WAM should have given. The 16 positions the
   car passes through, drawn as camera frames, become the **video target** (what the WAM should expect to see next).
4. **We train again.** The WAM is fine-tuned from its current weights for 16k steps. Every training batch is 75 %
   the original Expert data and 25 % DAgger moments, drawn from all rounds so far, so it doesn't forget earlier lessons.
5. **We test.** The fine-tuned WAM drives the 60 `dev` episodes on the Mac. Then the next round starts from it.

## One moment, worked through

Say the WAM is driving clockwise on an `outer` instruction. At Tick 143 it is 0.8 m right of the line and pointing
12° outwards, at 6 m/s. It's still on the road, but heading off.

- **Recoverable?** The Expert, started from exactly this position, gets back to the line within 3 s without crashing.
  Yes, so the moment is kept.
- **What the WAM saw** is stored as it was: the three camera frames at Ticks 137, 140 and 143 (from the WAM's own
  wobbly path), the speed reading and the instruction.
- **The answer** is the Expert's next 16 actions from there: steer firmly left, ease the throttle, then straighten.
- **The video target** is the 16 frames of the car swinging back toward the line.

The WAM then trains on this example like any other: "when you see *this*, do *that*, and expect to see *this
next*". This is exactly the kind of example it was missing.

## Our choices, and why

| Choice | Why |
|---|---|
| Start from the 64k bigger network | Best driver we have: it survives longest, so its drives cover more of each track and the forks |
| Keep only recoverable moments | A label for a hopeless position teaches a hopeless manoeuvre |
| Label with the clean Expert, 16 Ticks | The same kind of answer the WAM already learns from (an Action Chunk of 16) |
| Train actions and video on DAgger moments | Removing the video stream made driving worse; the video also shows what recovering looks like |
| Fine-tune, 16k steps, 25 % DAgger per batch | About 25 minutes per round on a 4090; a fixed share keeps a small new set from being repeated 50 times |
| Keep all rounds' data | Classic DAgger aggregates; training only on the newest round forgets earlier lessons |
| 3 rounds × 240 episodes, stop early if nothing moves after round 2 | Enough to see a trend without spending on a dead end |
| Drive and train on a rented RTX 4090, test on the Mac | About 10× faster training; closed loops stay on the Mac, where all earlier results were measured |

## Making sure the data is right

Two checks in `tests/test_wam_dagger.py` matter most:

- **The stored moment is exactly what the WAM saw.** For every kept moment, the frames, speed reading and instruction
  rebuilt from storage are bit-identical to what the driving WAM was shown at that Tick.
- **The labels are the Expert's own driving.** Rolling the Expert forward from a recorded position reproduces the
  original Expert data bit for bit.

Each round's data is stored in `data/dagger-sup16/round-N/`, with the exact track and look of every episode, so
the Mac and the rented Linux machine render it identically.

## How we will know it worked

After each round we look at two numbers on `dev`, next to round 0 (the 64k model as it is):

- **Crashes** should fall and the median crash Tick should rise.
- **The correction reflex** (steer vs. lateral offset) should move from about −0.17 toward the Expert's −0.51.

If both move, missing recovery data was a main cause of the crashes, and further rounds (or DAgger on other encoders)
are worth it. If neither moves after round 2, the model can't use the recovery labels, and we stop and rethink.

## Is this what Tesla does with interventions?

Yes, it's the same idea. When a Tesla driver takes over from Autopilot, that moment marks a situation where the
model went wrong, and what the human did next is the correct answer. Collecting those moments is DAgger with humans
as the teacher. The variant where a human only steps in when things go wrong is called *HG-DAgger* ("human-gated").

Our setup is easier in two ways. The teacher is a program, so it answers about every moment, not just the ones where
someone intervened. And it costs nothing, so we can label tens of thousands of moments per round.
