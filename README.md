# Jawab API

**A job interview you can practise aloud. The interviewer listens, asks again when something is missing, and the report
points at your own words.**
Jawab (جواب) is Arabic for "answer". You talk into the microphone. Afterwards you read what you said, how it sounded, what was
not in it, and which answer to do again. A teacher can open several rooms at the same time, listen live, and ask questions with
their own voice.

This repository is the backend: Python, FastAPI, WebSockets, PostgreSQL, ONNX Runtime. Hearing, speaking and judging run
on this server, on an ordinary processor. No recording leaves it.
Web app (SvelteKit): **[AI-Mock-Interview-fe](https://github.com/vaseem148/AI-Mock-Interview-fe)**

> The interviewers are synthetic voices. So are Arjun, Sofia, Ben and Amira, the sample candidates.

## Contents

[What it does](#what-it-does) · [The result in numbers](#the-result-in-numbers) · [Architecture](#architecture) ·
[Quick start](#quick-start) · [Whose turn is it?](#1-whose-turn-is-it) · [What was said](#2-what-was-said) ·
[The score](#3-the-score) · [The second question](#4-the-second-question) · [Watching a room](#5-watching-a-room) ·
[Security](#security) · [Tests](#tests) · [Deploy](#deploy) · [Limits](#limits)

## What it does

- **Asks aloud**, with four interviewers: one waits for you, one wants numbers, one gets bored, one has heard every
  rehearsed sentence. You can interrupt them, ask them to repeat, or say "give me a moment".
- **Notices when you have finished**, without a button, and does not take a pause for thinking as the end.
- **Asks a second time** when an expected point is missing, without giving it away.
- **Shows it live**: each word with its length and loudness, the points you have made, your pace, your "um".
- **Writes a report** in which every remark points at words you can play: filler words, hedges, silences, sentences that fade away.
- **Brings weak answers back** until they work, and then once more after 2, 6 and 16 days. The takes stand side by side.
- **Reads a CV and a job advertisement** and asks about the claim without a number and the skill that is missing.
- **Runs a group**: one link for a class, all rooms on one live board, one table at the end.
- **Lets a person in**: listen to a room, type a question for the interviewer, ask it yourself, or take over the interview.

52 questions with 230 expected points for backend, frontend, data, product and a first job. Your own questions work too.

## The result in numbers

Measured on a laptop without a graphics card (Ryzen 7 5825U, four threads).

**How long do you wait for an answer?** From the last word of a synthetic candidate to the first sound of the interviewer,
over WebSockets on the same computer. It contains the pause that shows that somebody has finished, the last words, the
judging of the answer and the voice.

| Interviews at the same time | Waits measured | Median | Longest |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 1.8 s | 2.3 s |
| 2 | 4 | 1.5 s | 2.2 s |
| 4 | 16 | 1.9 s | 4.2 s |

`uv run python scripts/talk.py --rooms 4` measures it on your computer.

**Is "um" really heard?** Most recognisers clean it away, and then there is nothing left to give feedback on. 60 utterances
from recorded meetings (AMI corpus) that were not used to choose the model:

| | |
| --- | ---: |
| Words written down wrongly | 8.6% |
| "um" and "uh" found | **85 of 91** |
| "um" and "uh" invented | 7 |
| Speed | 5.9 times faster than the speech |

A smaller model of the same family found 1 of 78 in the sample used for choosing.

**Does it judge like a person?** 246 decisions of the kind "did this answer make this point", written down beforehand and
set aside while the judge was tuned:

| | Decisions | Same verdict | Points it gave rightly | Points it found |
| --- | ---: | ---: | ---: | ---: |
| Technical questions | 189 | 85% | 78% | 87% |
| Stories ("tell me about a time ...") | 57 | 77% | 67% | 92% |
| All | 246 | **83%** | 75% | 88% |

So one verdict in six is wrong, more often too kind than too harsh, and stories are harder than facts. That is why each
point in the report shows the words it was found in, and has a button "I did say that".
`uv run python scripts/measure_judge.py` prints every wrong case.

## Architecture

```mermaid
flowchart LR
  M["Microphone<br/>16 kHz"] -- WebSocket --> E["Ear<br/>voice, pauses, end of turn"]
  E --> R["Recogniser<br/>words with times, um included"]
  R --> D["Director<br/>whose turn, what next"]
  R --> P["Measures<br/>pace, loudness, pitch, pauses"]
  D --> J["Judge<br/>which points were made"]
  J -->|a point is missing| Q["Second question<br/>from the bank or Claude"]
  Q --> V["Voice"]
  D --> V
  V -- WebSocket --> L["Loudspeaker"]
  D <--> G["Gallery<br/>whoever watches or takes over"]
  P --> B[("PostgreSQL<br/>answers, recordings, plan")]
  J --> B
```

```
jawab/speech     models, sound, turns, what a voice does while it says something
jawab/room       the conversation: listening, asking, being interrupted, being watched
jawab/review     points, habits, score, what to do again, and Claude
jawab/routes     the HTTP and WebSocket interface
jawab/core       database, sign-in, limits, settings
jawab/demo       the sample interviews and the sample class
bank             questions and expected points, as YAML
evals            the decisions the judge is measured with
```

PostgreSQL is the only service. Recordings are kept in it too, as MP3, so deleting a person deletes their voice.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). No Docker and no database to install: a PostgreSQL starts in `.pgdata/`.

```bash
uv sync
uv run python -m jawab      # http://localhost:4022/api/docs
```

The first start downloads the models (620 MB, fixed versions, checked by hash). Then start the
[web app](https://github.com/vaseem148/AI-Mock-Interview-fe) and press **Answer one question now**.

Everything above works without a key: second questions come from the bank, and the judge reads the answers. With a key,
Claude picks up what you have just said, writes one remark for each answer, and tells the answer again in your own facts:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

All settings are in [.env.example](.env.example).

## 1. Whose turn is it?

The hardest part of talking to a machine. People stop in the middle of a sentence to think, and they do not say "over".
A fixed silence is wrong either way: with one second it cuts people off, with three it feels dead.

A small model (Smart Turn) listens to the last eight seconds and says how finished they sound. If it is sure, 1.1 seconds
of silence are enough. If it is not, up to 3.6. A sentence that ends in "and" or "because" is not over, whatever the melody
says. Each interviewer multiplies this with their own patience.

It is still wrong sometimes, so being wrong has to be cheap. The next line is prepared while the candidate may go on. If they
do, the interviewer is quiet, both parts become one answer, and from then on this interviewer waits longer for this person.
People who start to talk while the interviewer is still speaking are heard from their first word: the last three
seconds are always kept.

All of this counts time in sound and not on the clock, so a slow network cannot turn into a pause.
The code: [ear.py](jawab/room/ear.py), [director.py](jawab/room/director.py).

## 2. What was said

An answer is cut into sentences and into groups of two and three. A model for natural language inference reads each of them
together with a claim, for example *"The speaker looks at the query plan first"*, and says whether one follows from the other.
It understands other words for the same thing and is sometimes carried away. A list of usual words for each point is blind
to meaning and never carried away. Both are added up; the two weights were chosen on one set of answers and measured on
another. The shortest passage that carries the point is what the report marks in blue: [coverage.py](jawab/review/coverage.py).

What Claude finds only counts when the words it quotes are really in the transcript.

## 3. The score

100 points for each answer, and the report shows the sum:

- **70 for what was said.** Each expected point counts the same. One that only came after a second question counts 60%.
- **30 for how it was said**, minus the cost of each habit. A habit is only named when others would notice it: more than four
  "um" a minute, more than 185 words a minute, a silence of three seconds, "kind of" twice.

There is no score for an accent, for the pitch of a voice, or for a face. There is no camera.

## 4. The second question

Each point in the bank has a question of its own that asks for it without naming it: "What does this index cost you?" With a
key, Claude writes one that refers to what was just said. It has four seconds, then the bank asks. Nobody waits for a model.

## 5. Watching a room

A room tells its visitors everything it tells the candidate, plus the points and the pace. Somebody who comes in later gets
what has happened since the last question. Sound is only sent to the one who listens, so a board with many rooms stays light.

Whoever holds the group can type a question that the interviewer says next, or press a button and ask it themselves. Their
voice goes straight to the candidate, and is written down for the report while the candidate already answers. After "take
over", the interviewer stays quiet until they are asked to go on, or until two minutes have passed without a question.

The candidate always sees who is listening, and knows before the start that the recording is shared.

## Security

- **Voices stay here.** The models run in this process. Claude, if used, gets text and never sound.
- **WebSockets** are opened with a ticket that works once, for 60 seconds, for one room. Other origins are refused, and a
  ticket for a room does not open a board.
- **Sessions, tickets and shared links** are stored as hashes, passwords with Argon2id. Sign-in takes as long for
  an unknown address as for a wrong password.
- **What people say or upload is data.** Claude has no tools here, its answers have to fit a schema, and quotes are checked.
- **Uploads** have a limit of 5 MB. Word files are read without entities and without a network.
- **Deleting means deleting.** Guests are removed with their recordings after 7 days, after 30 when they joined a group.
  Shared links end after 14 days. An interview belongs to the candidate, who can delete it at any time.
- **The table for spreadsheets** cannot carry a formula in somebody's name.

## Tests

```bash
uv run pytest
uv run ruff check . && uv run mypy jawab
```

81 tests against a real PostgreSQL. Whole interviews are held over real WebSockets with a stand-in for the models, faster than
real time: thinking pauses, interruptions, a lost connection, a teacher who takes over. To talk to the real models:

```bash
uv run python scripts/talk.py            # an interview with a synthetic candidate, needs the server
uv run python scripts/measure_judge.py   # the table above
```

## Deploy

[Dockerfile](Dockerfile) and [render.yaml](render.yaml) are ready to use with any PostgreSQL 16, for example Neon. Plan 2 GB
of memory. The waiting times above are with four threads, and fewer make them longer. `ROOMS` says how many interviews one
server holds at the same time; whoever comes after that is told that the house is full.

## Limits

- English only. The recogniser knows more languages, the questions and the judge do not.
- One verdict in six is wrong, see above. The score is good for comparing yourself with last week, and not for
  choosing whom to hire. The group board is made for classes and training.
- The expected answers and the decisions the judge is measured with were written by the author of the code.
- The code for Claude is tested against a stand-in for its API. No real call has been made yet.
- Rooms live in the memory of one server. Two servers need sticky connections, and a board only sees the rooms of its own server.
- Four rooms at once are the most that this has been tried with, and all the candidates were synthetic voices.
- Rate limits are counted in the memory of one server.
- The Docker image and the Render setup have not been run yet.

## Models

| | | |
| --- | --- | --- |
| Hearing | [Parakeet Redux](https://huggingface.co/moondream/parakeet-redux), after NVIDIA Parakeet TDT 0.6b v3 | CC BY 4.0 |
| Speaking | [Supertonic 3](https://github.com/supertone-inc/supertonic) | OpenRAIL-M |
| Whose turn | [Smart Turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3), [Silero VAD](https://github.com/snakers4/silero-vad) | BSD-2, MIT |
| Judging | [DeBERTa v3 xsmall, zero-shot](https://huggingface.co/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33) | MIT |

## License

MIT, see [LICENSE](LICENSE). The models have their own licenses.
