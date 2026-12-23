# How to demo the two main features

A step-by-step script for presenting the web demo, about 8–10 minutes. Each step
says what to click, what the audience should see and what to say. The numbers
are what the page shows with the default **All three seeds** setting.

## Before you start (2 minutes, before the audience arrives)

1. From the repository root run:
   ```
   python web/server.py --open
   ```
2. Wait until the terminal prints `Checkpoints loaded: 9 of 9`. The status chip
   at the top of the page then reads **Live · 9 checkpoints · CPU**.
3. Wait for the first sample to finish. The status bar under the picker should
   say "Scored with all nine checkpoints". Results you have already seen then load
   instantly, so the two report cases below are worth clicking once in advance.
4. Leave **Checkpoints** on **All three seeds**. The single-seed options are
   faster but give different numbers from the ones below.

If the server cannot run, open `web/static/index.html` directly. Both report
cases below still work from saved outputs, but your own text does not.

---

## Feature 1: Length extrapolation explorer

**The point to make:** the models were trained on 256-token windows. Giving them
512 tokens of context made predictions worse, not better. Sinusoidal degraded
much more than RoPE, and static NTK removed most of RoPE's penalty.

### Step 1. A sinusoidal failure, caused by positions

1. In the explorer, under **Cases from the report**, click
   **Sinusoidal: largest harm `=`** (validation article 13, token 2304). This is
   also the sample the page opens with.
2. In **What the model reads**, click **256**. The target `=` is a heading
   marker, and every model predicts it almost perfectly (NLL ≈ 0.00, p ≈ 1).
3. Click **384**, then **512**, and watch the **Sinusoidal** card:

   | Context | Sinusoidal NLL | Probability of `=` | Rank |
   |---|---|---|---|
   | 256 | 0.00 | ≈ 1 | 1 |
   | 384 | 9.16 | 1.1e-4 | 72 |
   | 512 | 15.25 | 2.4e-7 | 1,673 |

   *Say:* "Same target and same recent text, just more history, and the correct
   token becomes about 4 million times less likely. The top guess turns into a
   newline."
4. Point at the other cards at 512. RoPE still predicts `=` (NLL 0.40), and
   RoPE + NTK almost perfectly (0.01). Learned absolute shows **Not defined**,
   because its table has only 256 rows. The learned grid stretches those rows
   over 512 positions instead (NLL 0.21).
5. Point at the **line chart** and the **colour grid** (loss change from 256
   tokens: blue helped, red hurt). The sinusoidal row turns deep red at 384 and 512.

### Step 2. A RoPE failure, caused by the added text

1. Click **RoPE: largest harm `"`** (article 48, token 1280: the closing quotation
   mark after an episode title).
2. Step through the lengths again and compare RoPE with its two extensions:

   | Context | RoPE | RoPE + NTK | RoPE + PI |
   |---|---|---|---|
   | 256 | 2.16 | 1.37 | 1.39 |
   | 512 | 9.79 | 5.41 | 1.52 |

   *Say:* "Even RoPE can fail badly on a single token. NTK keeps every trained
   weight and only changes the rotation frequencies, and here it removes more than
   half of the damage."
3. Above the colour grid, click **Study average**, so a single token isn't
   mistaken for the result. Across 1,712 validation targets, the mean change from
   256 to 512 tokens is:
   - Sinusoidal: +0.60 nats
   - RoPE: +0.30 nats
   - Learned grid: +0.07 nats
   - RoPE + NTK: +0.08 nats
   - RoPE + PI: ≈ 0, but PI already costs about 0.2 nats at 256 tokens, because
     it halves every angle.

### Step 3. Your own text (needs the live server)

1. Click **Your own text**. The box is filled with the current article window.
2. Edit the last sentence, or paste your own long paragraph, and click
   **Score the last token**.
3. After scoring, click any token in the context to make it the new target.

*Say:* "This is live inference from the nine checkpoints, not saved results."
If the text is too short, the longer lengths show "unavailable": there isn't
enough history before the target.

---

## Feature 2: Position shift and context intervention lab

**The point to make:** going from 256 to 512 tokens changes two things at once.
The recent 256 tokens move to positions 256–511, and 256 earlier tokens appear in
front of them. Conditions A–D separate these two changes.

Scroll down to the lab. It uses the sample chosen in the explorer.

### Step 1. Explain the four conditions (use the diagram)

Click **A**, **B**, **C** and **D** in turn. The diagram and the token strip show
what the model reads and at which position indices. The suffix (last 256 tokens)
is identical in all four.

| Condition | Input | Suffix positions |
|---|---|---|
| A | suffix only | 0–255 (the ordinary 256-token input) |
| B | suffix only, shifted | 256–511, nothing before it |
| C | real prefix + suffix | 256–511 (the ordinary 512-token input) |
| D | unrelated prefix + suffix | 256–511, prefix from another article |

Then name the contrasts in the loss table:
- **B − A**: position shift alone;
- **C − B**: effect of the real prefix;
- **D − B**: effect of an unrelated prefix;
- **C − D**: whether the prefix's content matters.

### Step 2. Sinusoidal: the positions do the damage

In the explorer, pick **Sinusoidal: largest harm `=`** again. In the lab, select
the **Sinusoidal** row:

| | A | B | C | D |
|---|---|---|---|---|
| Sinusoidal NLL | 0.00 | 13.40 | 15.25 | 14.49 |

*Say:* "Moving the same 256 tokens to new positions (B − A) costs 13.40 of the
15.25 nats. Nothing was added to the input; the model has simply never seen these
positions."

Then select **RoPE** on the same token: A and B are both 0.00. RoPE depends only
on the distance between tokens, so a uniform shift changes nothing, and B − A = 0
by construction.

### Step 3. RoPE: the added text does the damage

Pick **RoPE: largest harm `"`** and select the **RoPE** row:

| | A | B | C | D |
|---|---|---|---|---|
| RoPE NLL | 2.16 | 2.16 | 9.79 | 7.94 |

*Say:* "The shift costs nothing (B − A = 0). All the loss comes from adding a
prefix (C − B = +7.63). An unrelated prefix also hurts (D − B = +5.78), so much of
the damage comes from having more text to attend to, not from what it says."

### Step 4. Compare with the study average

Point at **This token against the study average**. Averaged over the 1,712
validation targets and 3 seeds:

| Contrast | Sinusoidal | RoPE |
|---|---|---|
| B − A, position shift | +0.76 | 0.00 |
| C − B, real prefix | −0.16 | +0.30 |
| D − B, unrelated prefix | +0.01 | +0.45 |
| C − D, prefix content | −0.16 | −0.15 |

*Say:*
- Sinusoidal fails on the new positions. On average, the real prefix even helps
  it slightly compared with B.
- RoPE ignores the shift but is hurt by any added prefix, an unrelated one more
  than the real one.
- For both models, real context beats an unrelated prefix by about 0.15 nats.

**Caveat to mention, from the report:** a prefix also adds 256 extra keys for
attention, changes the softmax normalization and creates query–key distances
above 255, which never occurred in training. These conditions do not separate
those effects. The study ran the four conditions only for sinusoidal and native
RoPE, so the grid, PI and NTK rows have no study average.

---

## If someone asks

- **"Are these numbers live?"** Each panel's corner label says: *Live inference*
  (computed now), *Precomputed · saved outputs*, *Precomputed · study* or
  *Illustration*.
- **"Why is learned absolute missing at 384 and 512?"** Its table has 256 rows, so
  positions 256 and above have no embedding. The learned grid stretches the same
  rows over 512 positions without retraining.
- **"Did you retrain for PI or NTK?"** No. Both change only how positions are
  turned into rotation angles at inference time.
