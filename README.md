# Tiny Text Goblin

Tiny Text Goblin is a self-contained browser app for learning next-character
prediction in small steps.

Phase 1 shows a character-level n-gram model built from counts and
probabilities. Phase 2 adds a tiny neural next-character predictor. Phase 3
adds a tiny transformer-style model with real self-attention values and an
attention heatmap.

There is no backend, no build step, no external API, and no ML library.

## Run It

Open `index.html` in a browser.

You can also serve the folder with any static server, for example:

```powershell
python -m http.server 8000
```

Then visit `http://localhost:8000`.

## Step 1: N-gram Baseline

The n-gram model learns the probability of the next character after a context
of N previous characters. If the selected order is 2 and the corpus often
contains `the`, then the context `th` will assign a high probability to `e`.

The model stores direct counts:

```text
context "th" -> e: 12, a: 1, i: 1
```

Those counts become probabilities:

```text
e = 12 / 14
a =  1 / 14
i =  1 / 14
```

## Step 2: Tiny Neural Predictor

The neural model predicts the same thing: the next character. It does not store
direct counts for each exact context. Instead, it learns weights.

The Phase 2 network:

1. Builds a character vocabulary from the selected corpus.
2. Converts context characters into learned embeddings.
3. Concatenates those embeddings.
4. Passes them through one tanh hidden layer.
5. Produces one softmax probability for every vocabulary character.
6. Uses cross-entropy loss and SGD to update weights.

## Step 3: Tiny Transformer

The transformer-style model is still a next-character predictor. Its core new
idea is self-attention: context positions can compare themselves with the other
positions before producing the final prediction.

The Phase 3 model:

1. Builds token embeddings and positional embeddings.
2. Creates a query, key, and value vector for each context position.
3. Compares queries and keys with dot products.
4. Applies softmax so each query position has attention weights that sum to 1.
5. Mixes value vectors using those attention weights.
6. Sends the final position through a small feed-forward layer.
7. Produces next-character probabilities with softmax.
8. Trains with cross-entropy loss and SGD.

## What Attention Means

- A **query** asks: what is this position looking for?
- A **key** says: what information does this position offer?
- A query-key dot product becomes an attention score.
- Softmax turns scores into attention weights.
- A **value** is the information that gets mixed according to those weights.

The attention heatmap shows real attention weights from the current forward
pass. Rows are query positions. Columns are key positions. Brighter cells mean
more attention.

Use the **Inspect token position** selector to choose a row and see exactly how
that token distributes its attention across the context.

## Controls

- **Source** chooses Shakespeare, Procian, or custom text.
- Built-in corpora are labeled by size: tiny or medium. Custom text is labeled
  custom.
- **Training text** can be edited directly.
- **Seed text** starts generation for all model types.
- **Generated length** controls how many new characters are sampled.
- **Temperature** controls sampling randomness.
- **1. N-gram** keeps the count-based workflow.
- **2. Neural** exposes context length, hidden size, learning rate, batch
  stepping, epoch training, pauseable training, and generation.
- **3. Transformer** exposes context length, embedding size, learning rate,
  batch stepping, epoch training, pauseable training, generation, and attention
  inspection.
- **Compare** samples from the n-gram baseline, neural model, and tiny
  transformer with the same corpus, seed, length, and temperature.
- **Build Checkpoints** in the neural and transformer tabs trains a temporary
  copy of the model and shows generated samples after 0, 1, 3, 6, and 12
  epochs.

The neural and transformer loss charts show sampled evaluation loss, not the
latest mini-batch loss. Mini-batch loss can bounce from batch to batch; sampled
evaluation loss is a steadier signal for whether training is improving the
model.

The What Changed panels summarize the intended training effects: loss drops,
probabilities sharpen, common character sequences improve, and output becomes
more like the selected corpus.

## Built-in Corpora

The tiny Shakespeare sample uses a short public-domain excerpt from Hamlet. It
has older punctuation, poetic phrasing, and familiar English letter patterns.

The tiny Procian sample is a deliberately odd fake corpus about robots, token
furnaces, deployment goblins, tree museums, macaroni art, and operational
rituals. It shows that the same model machinery learns a different local style
from a different dataset.

The medium Christmas Carol excerpt is a larger public-domain passage from
Charles Dickens. It trains more slowly than the tiny samples, but it gives the
models more repeated word shapes, punctuation, spacing, and sentence rhythm.

Tiny corpora train quickly and are useful for seeing mechanics. Their output is
often brittle because there are few examples. Medium corpora take longer, but
their statistics are more textlike.

## Validation

The app includes self-checks for:

- n-gram probability sums,
- n-gram generated length,
- neural softmax probability sums,
- neural output shape matching vocabulary size,
- neural finite loss,
- neural tiny-sample loss reduction,
- transformer attention row sums,
- transformer softmax probability sums,
- transformer output shape matching vocabulary size,
- transformer finite loss,
- transformer tiny-sample loss reduction,
- transformer generation length.

## Simplifications

This is an educational browser app, not a production ML system.

- The transformer uses one attention head and one block.
- The transformer predicts from the final context position.
- Training uses small SGD steps on CPU.
- There is no layer normalization, dropout, optimizer state, batching tensor
  library, tokenizer, checkpointing, or GPU acceleration.
- The vocabulary is character-level and comes only from the current corpus.
- Unknown seed characters fall back to a known corpus character.

## How This Differs From Real LLMs

Modern language models use many layers, many attention heads, large token
vocabularies, massive datasets, specialized optimizers, normalization, residual
paths, large-scale matrix kernels, and careful training infrastructure.

Tiny Text Goblin keeps the core next-token and attention ideas visible by making
the model small enough to inspect in the browser.

## Limitations

- None of the models understand text.
- Small corpora produce brittle and repetitive output.
- Higher n-gram order can overfit exact fragments.
- Neural and transformer output starts rough because weights begin random.
- The transformer is intentionally tiny and may need several epochs before its
  generated text reflects the corpus.
- Temperature changes sampling behavior, but it cannot add knowledge.

## Future Phase 4 Ideas

- Save and load trained weights.
- Compare checkpoints before and after training.
- Add a guided lesson mode.
- Add per-example loss inspection.
- Add a second attention head and compare head behavior.
- Export generated samples and model summaries.
