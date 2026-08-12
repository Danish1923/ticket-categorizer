# Auto Email / Ticket Categorizer

AI/ML Intern Assessment submission

## What this is

A small NLP classifier that reads a support ticket (subject + body text) and
predicts which department it should go to: **Billing**, **Technical**, **HR**,
or **General**. Idea is it sits in front of a live ticket queue and makes a
quick, defensible routing decision instead of someone manually sorting tickets.

## Approach

- Cleaned the text first — lowercased everything, stripped out punctuation and
  extra whitespace. Stopwords are handled by TF-IDF itself (`stop_words='english'`)
  instead of doing that manually.
- Converted text to features using **TF-IDF**, with unigrams + bigrams
  (`ngram_range=(1,2)`). Bigrams helped because a lot of these tickets are
  really phrase-driven — "not working" or "log in" mean more together than
  as separate words.
- Trained a **Multinomial Naive Bayes** classifier. Went with NB over
  Logistic Regression mainly because it's the standard baseline for
  text classification on small datasets like this — it's fast, works well
  with TF-IDF/bag-of-words style features, and doesn't need much tuning to
  get decent results. Didn't try Logistic Regression this round, but it'd
  be a reasonable thing to compare against with more time.
- I didn't get an actual labeled dataset provided with the assessment, so
  I wrote my own set of ~80 sample tickets (20 per category) to train and
  test on. If a real dataset gets provided separately, swapping it in is a
  one-line change (just load a CSV with `text` and `category` columns
  instead of the hardcoded list).

## Results

~70% accuracy on a held-out test split (20% of the data, stratified so each
category is represented). Full precision/recall/F1 and confusion matrix
print out when you run the script. Technical and Billing tickets are
classified quite reliably; HR is where the model struggles most, likely
because HR tickets share vocabulary with General ones ("policy", "request",
"leave", etc.) and there isn't a lot of data to pull those apart cleanly.

## Handling tickets that don't clearly fit

This was one of the things I wanted to handle properly instead of just
picking the top prediction and moving on:

- Every prediction comes with a **confidence score** (the model's predicted
  probability for that category).
- If confidence is **below 60%**, the ticket gets flagged as
  `NEEDS HUMAN REVIEW` instead of being auto-routed. So a genuinely
  ambiguous ticket doesn't silently get dumped in the wrong queue — it goes
  to a person instead.
- On top of the category, there's a simple keyword-based **priority tag**
  (`URGENT` / `normal`) — checks for words like "down", "urgent", "crash",
  "not working", etc. This is separate from the ML model on purpose, since
  urgency is more about specific trigger words than topic, and a rule is
  more transparent/predictable for something like that than training
  another classifier on this little data.

## Running it

```bash
pip install pandas scikit-learn

python3 ticket_categorizer.py          # trains, evaluates, predicts 7 sample tickets
python3 ticket_categorizer.py --live   # same, plus an interactive prompt to type in your own ticket
```

No external dataset file needed — the script has the sample data built in.

## What I'd improve with more time / more data

- Get an actual real-world ticket dataset instead of the one I wrote —
  real tickets are messier and less "keyword-obvious" than what I could
  come up with myself.
- Try Logistic Regression / linear SVM alongside Naive Bayes and compare
  per-class F1, not just overall accuracy — HR in particular could probably
  use a different model or more features.
- Add proper k-fold cross-validation instead of a single train/test split —
  with only 80 rows, one split can be a bit lucky or unlucky.
- Turn the keyword-based priority tagging into something a bit smarter,
  since it currently misses paraphrased urgency (e.g. "we've been stuck
  since yesterday" wouldn't trigger any of the current keywords).
- Wrap the CLI into a small Streamlit app so it's easier to demo without
  needing to run it from a terminal.

## Files

- `ticket_categorizer.py` — full pipeline: data, preprocessing, training,
  evaluation, prediction, CLI demo.
