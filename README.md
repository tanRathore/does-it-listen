# does-it-listen

When a music model answers a phrase you just played, how much of its answer depends on what you played?

## Why I care

I work on MusicFormer, a model that generates symbolic music. A continuation can sound fine and still have nothing to do with its prompt, and listening alone does not tell the two apart.

The jam_bot from the MIT Media Lab is where this question plays out on stage. It fine-tunes the Anticipatory Music Transformer on Jordan Rudess's playing and improvises with him on stage. The ISMIR 2025 paper evaluates it with an audience survey and a listening study, and the NIME 2026 paper leaves call and response for the reader to judge by listening to samples. ReaLchords (ICML 2024) shows what is at stake: after the melody was transposed up a tritone midway, an accompaniment model trained by maximum likelihood dropped in quality and did not recover.

I wanted a score for the same question that needs no listeners.

## The score

Take a call `h` and a response `r`. Ask the model how likely `r` is after `h`, and how likely it is after 16 other phrases of the same length from other pieces. The score is the gap in bits, per response note:

```
listening(r, h) = [ log2 p(r | h) - mean_k log2 p(r | h_k) ] / notes in r
```

Zero means the response would be just as likely after someone else's phrase. For the model's own samples the expected value is the average KL divergence between its answers to two different phrases.

The same swap one note at a time gives the per-note numbers in the demo: replace one note of the call with the note in that position from the other phrases, and see how many bits the response loses.

A parrot scores high on this, so the score is always shown next to a copy rate: the share of pitch trigrams in the response that already occur in the call.

## How it works

| File | What it does |
|---|---|
| `data.py` | ASAP performance MIDI to tokens, four per note: time since the last note, pitch, duration, velocity |
| `model.py`, `train.py` | decoder-only transformer, 4 layers, width 192, 1.9M parameters, 4,000 steps |
| `listen.py` | the score, note-to-note attribution, sampling, the parrot and Markov baselines |
| `measure.py` | the benchmark on held-out pieces, writes `results/` |
| `app.py`, `static/index.html` | the demo |
| `amt.py`, `nautilus/amt-job.yaml` | the same benchmark with the Anticipatory Music Transformer as player and as judge, and the cluster job that ran it |

Pieces are split, not performances, so no piece in the test set was seen in training (215 pieces train, 20 test).

## Run it

```bash
sh run.sh
```

Then open http://localhost:8000. Play with the keys A to ', or load a sample phrase, and press Enter. In a browser with Web MIDI, such as Chrome, the "MIDI keyboard" button lets a real keyboard play, with its own touch instead of one fixed loudness. I tested that path with simulated MIDI messages, not with an instrument.

Threads run from your notes to the notes of the answer. Each note of the answer is tied to the three notes of yours it leaned on most, measured by swapping that one note for a note from another phrase. Point at a note to follow its threads. Tick "jam" and the model answers whenever you stop playing, and the strip at the bottom keeps the score of every exchange next to the real pianist's 1.78.

To retrain from scratch:

```bash
git clone --depth 1 https://github.com/fosfrancesco/asap-dataset data/asap
.venv/bin/python data.py
.venv/bin/python train.py
.venv/bin/python measure.py
```

The shipped checkpoint took 51 minutes on a 2-core CPU under Linux. The code picks MPS when it is available. I have only run it on CPU.

## Results

300 phrases from held-out pieces, 16-note call, 16-note response. Brackets are 95% bootstrap intervals.

| Response comes from | Listening, bits per note | Copy rate |
|---|---|---|
| the pianist's real next 16 notes | 1.78 [1.71, 1.84] | 0.04 |
| this model, temperature 1.0 | 1.79 [1.73, 1.85] | 0.00 |
| this model, temperature 0.7 | 2.19 [2.12, 2.25] | 0.01 |
| this model, temperature 1.3 | 1.50 [1.44, 1.55] | 0.00 |
| the same model with the call hidden | -0.01 [-0.09, 0.07] | 0.00 |
| parrot (replays the call) | 2.37 [2.30, 2.43] | 1.00 |
| Markov chain on the call's own notes | 2.44 [2.38, 2.51] | 0.84 |

![map](results/map.png)

What I take from this:

1. The score puts things where they should be. A model that never heard the call sits at zero. The parrot and the Markov chain score highest, and the copy rate shows why.
2. At temperature 1.0 the model's answers depend on the call about as much as the pianist's real continuation does.
3. It listens mostly to the recent past. With only the last note of the call the score is 0.31, with 4 notes 0.93, with 16 notes 1.66, with 64 notes 2.03. Half of the per-note attribution sits on the last 4 notes.
4. The call matters most at the start of the answer. For the pianist's real continuation it is worth 7.5 bits on the first note, 1.0 by the eighth and 0.3 by the sixteenth.
5. It follows register more than key. I repeated the ReaLchords test: transpose the call up a tritone and sample again with the same random numbers. The answer's average pitch moved 4.2 of the 6 semitones, but its pitch classes followed the full tritone in only 19% of cases and did not move at all in 28%.
6. More than half of the score is the piece, not the phrase. On another 300 phrases I compared against other passages of the same performance instead of phrases from other pieces. The pianist's score falls from 1.79 [1.74, 1.85] to 0.77 [0.71, 0.82], and the model's own answers from 1.74 [1.68, 1.80] to 0.94 [0.89, 1.00]. So 0.77 bits per note belong to this phrase and no other. The rest is key, tempo and register, which any passage of the piece shares.

![context](results/context.png)

## With the Anticipatory Music Transformer as player and judge

`amt.py` scores the same 300 phrases with the three public checkpoints of the Anticipatory Music Transformer, the model the jam_bot fine-tunes. Each checkpoint answers the calls, with its notes limited to the piano, and each one judges the pianist, its own answers and the answers of my small model. My small model judges all of them in return. The ISMIR paper names the medium checkpoint as the one the jam_bot starts from. Before the run I checked my encoding of a phrase against the reference library on 200 phrases, token for token, and the batched scoring against scoring one step at a time. It ran as one job on a GPU of the NRP Nautilus cluster, and the numbers are in `results/amt_small.json`, `amt_medium.json` and `amt_large.json`.

Listening in bits per note:

| Response comes from | Judged by my model | By AMT small | By AMT medium | By AMT large |
|---|---|---|---|---|
| the pianist's real next 16 notes | 1.78 [1.71, 1.84] | 1.78 [1.60, 1.95] | 1.34 [1.13, 1.54] | 1.58 [1.46, 1.70] |
| the judge's own answers | 1.81 [1.75, 1.87] | 4.78 [4.62, 4.93] | 2.99 [2.06, 3.87] | 1.71 [1.24, 2.13] |
| the other model's answers | 0.57, 0.32, 0.47 | 0.66 [0.51, 0.81] | 0.84 [0.58, 1.07] | 0.75 [0.63, 0.85] |
| the judge's own answers with the call hidden | -0.01 [-0.09, 0.07] | 0.11 [-0.03, 0.26] | -0.07 [-0.76, 0.66] | -0.03 [-0.25, 0.19] |
| parrot | 2.37 | 6.47 | 3.30 | 3.94 |
| Markov chain | 2.44 | 4.45 | 2.65 | 2.99 |

(In the first column the other model is AMT small, medium and large, in that order. In the other three it is my small model.)

The tritone test, for each model's own answers:

| Player | Followed the tritone | Did not move | Register moved, of 6 semitones |
|---|---|---|---|
| my small model | 19% | 28% | 4.2 |
| AMT small | 8% | 29% | 3.4 |
| AMT medium | 5% | 54% | 1.1 |
| AMT large | 9% | 45% | 2.5 |

What I take from this:

1. The check holds for every judge. With the call hidden, each one gives a score of zero within its interval.
2. The pianist's real continuation gets 1.3 to 1.8 bits per note from four different judges. That is the one number here that does not depend on who is judging.
3. A model's own answers are another matter. Every judge rates its own answers at or above the pianist, and rates the other model's answers far below, at 0.3 to 0.8. So the score should come from a judge that did not play.
4. The parrot still scores highest under every judge, so the score can only be read next to the copy rate.
5. Off the shelf, the Anticipatory Music Transformer follows a tritone shift in fewer than one answer in ten. These checkpoints were not trained for call and response, and the jam_bot fine-tunes them, so this is a baseline for the pretrained model and says nothing about the jam_bot.
6. 170 of the medium checkpoint's 300 answers stopped before the 16 notes I asked for (38 for large, 1 for small). That is probably why its intervals are so wide, and I would not lean on the medium column until I understand it.

## Limitations

- A model that judges its own answers flatters them. The score uses the judge's own probabilities, and the run above shows how much that matters: an answer gets 1.7 to 4.8 bits per note from the model that played it and 0.3 to 0.8 from the other one. For the pianist rows the model is only a judge. Either way the score measures what a model thinks depends on the call, not what a musician would hear.
- The model is small and trained for under an hour. It produces piano texture, not music you would want to jam with.
- The calls are 16-note windows cut from solo classical performances. That is not the same as two people trading phrases.
- The headline numbers use phrases from other pieces as the reference, and result 6 shows that more than half of such a score is the piece. The stricter reference still comes from the same performer on the same day.
- The Markov baseline is a simple variable-order chain over the call's own notes. It is in the spirit of Pachet's Continuator, not a reimplementation.
- Laptop keys have no velocity, so everything you play is sent at velocity 80.

## What I'd do next

- Fine-tune a checkpoint for responsiveness and see whether the score from an outside judge moves.
- Collect real call and response pairs and see where human answers land on the map.
- Find out why the medium checkpoint stops early.

## Data and references

- ASAP dataset, Foscarin et al., ISMIR 2020, CC BY-NC-SA 4.0: https://github.com/fosfrancesco/asap-dataset. The checkpoint is trained on it.
- Blanchard et al., "The JAM_BOT, a Real-Time System for Collaborative Free Improvisation with Music Language Models", ISMIR 2025: https://archives.ismir.net/ismir2025/paper/000088.pdf
- Blanchard et al., "Enhancing Expressive Musical Conversation in the jam_bot", NIME 2026: https://nime.org/proceedings/2026/nime2026_73.pdf
- Wu et al., "Adaptive Accompaniment with ReaLchords", ICML 2024: https://proceedings.mlr.press/v235/wu24c.html
- Thickstun et al., "Anticipatory Music Transformer", TMLR 2024: https://arxiv.org/abs/2306.08620
- Pachet, "The Continuator: Musical Interaction with Style", 2003
