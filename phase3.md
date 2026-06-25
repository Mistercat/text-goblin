You are continuing work in the current repository.

Phase 1 added a character-level n-gram predictor.
Phase 2 added a tiny neural next-character predictor.

Your task is Phase 3: add a tiny character-level transformer-style model with an attention visualization.

Do not remove existing n-gram or neural baseline functionality.
Do not rewrite the whole app.
Preserve existing controls and educational explanations.

Goal:
Teach the core idea of self-attention by training a very small character-level transformer-like model that predicts the next character from a context window.

Technical constraints:

* Browser app using plain JavaScript.
* No backend.
* No external ML libraries.
* No GPU requirement.
* Keep the model very small.
* It is acceptable for training to be slow-ish, but it must be usable on a normal machine.
* If a full trainable transformer is too much, implement the smallest honest version possible and document simplifications.

Suggested architecture:

* character vocabulary from selected corpus,
* context length 8 to 32,
* token embeddings,
* positional embeddings or simple positional encoding,
* one self-attention block,
* one small feed-forward layer,
* output softmax over next character,
* cross-entropy loss,
* SGD or mini-batch training.

Keep dimensions small:

* embedding dimension: 8, 16, or 32
* heads: 1 at first, optionally 2
* feed-forward hidden dimension: small
* batch size: small

Important:
The attention mechanism should be implemented explicitly enough to teach:

* queries,
* keys,
* values,
* attention scores,
* softmax attention weights,
* weighted sum of values.

Visualization:
Add an attention panel:

* show the current context characters,
* show an attention heatmap,
* show which previous characters each position attends to,
* show next-character output probabilities,
* allow selecting a token position to inspect its attention distribution.

Add explanatory captions:

* “Each character creates a query: what am I looking for?”
* “Each character creates a key: what information do I offer?”
* “Attention compares queries and keys.”
* “The model uses attention weights to mix value vectors.”
* “This helps the model use relevant earlier characters.”

Controls:

* Select model: n-gram / simple neural / tiny transformer
* Train tiny transformer / pause
* Step one batch
* Reset transformer
* Context length
* Embedding size
* Learning rate
* Generate text
* Temperature

Comparison:
Allow generated samples from:

* n-gram,
* simple neural model,
* tiny transformer,
  using the same corpus and seed text where possible.

Educational goal:
Make it clear that the transformer is still doing next-character prediction, but with a different architecture that lets positions interact.

Validation:
Add self-checks:

* attention weights sum to approximately 1 for each query position,
* output probability sums to approximately 1,
* loss is finite,
* training on a tiny repeated sample reduces loss,
* generated text works after training.

README:
Update README with:

* what attention is,
* what queries/keys/values are,
* how this tiny transformer is simplified,
* how it differs from real LLMs,
* why scaling this basic idea leads toward modern language models,
* known limitations.

Quality expectations:

* Keep it educational and honest.
* Avoid visual clutter.
* Prefer a small working transformer over an ambitious broken one.
* Do not use placeholder fake attention values; visualize real values from the model.
* Preserve all existing functionality.

At the end, report:

* files modified,
* transformer features added,
* how to use the attention visualization,
* limitations,
* future Phase 4 ideas such as checkpoint comparison, guided lesson mode, or saving/loading trained weights.

