You are continuing work in the current repository.

Phase 1 already built a browser app that teaches character-level n-gram next-character prediction.

Your task is Phase 2: add a tiny neural next-character predictor.

Do not remove the n-gram model. Preserve it as a baseline.

Goal:
Add an educational character-level neural network that learns to predict the next character from a fixed-length context.

This should help users compare:

* count-based n-gram prediction,
* learned neural prediction.

Technical constraints:

* Browser app using plain JavaScript.
* No backend.
* No external ML libraries.
* Implement the neural network math manually.
* Keep the model small enough to train on CPU in a normal browser.
* No GPU requirement.

Model:
Implement a tiny neural next-character model.

Suggested architecture:

* character vocabulary from selected corpus,
* fixed context length, e.g. 8 or 16 characters,
* each context represented as one-hot vectors or learned embeddings,
* one hidden layer,
* output softmax over vocabulary characters,
* cross-entropy loss,
* SGD or mini-batch gradient descent.

Keep it simple and readable. This is educational, not production ML.

Controls:

* Select corpus: Shakespeare / Procian / custom
* Context length selector
* Hidden size selector
* Learning rate
* Train / pause
* Step one batch
* Train one epoch
* Reset neural model
* Generate text using neural model
* Temperature slider
* Compare with n-gram generation

Display:

* current training loss
* current epoch / batch
* training progress
* current context
* target next character
* predicted next character
* probability distribution over next characters
* generated text

Visualization:
Add neural-model visualizations:

* show context characters as input tokens,
* show simple embedding or input representation,
* show hidden layer activations,
* show output probabilities,
* show loss decreasing over time,
* show a small “weights changed” indication after a training step.

Do not try to visualize every weight if it becomes cluttered.
Use selected examples and small heatmaps where helpful.

Educational explanation:
Add text explaining:

* how the neural model differs from the n-gram model,
* what learned weights are,
* why the model can generalize across contexts better than raw counts,
* what loss means,
* how backprop updates weights,
* why the output is still next-character prediction, not understanding.

Validation:
Add self-checks:

* output probability sums to approximately 1,
* forward pass output shape matches vocabulary size,
* loss is finite,
* training on a tiny repeated sample reduces loss,
* generation works after training.

README:
Update README with:

* Phase 2 neural model description,
* how to compare n-gram vs neural output,
* simplifications,
* limitations,
* suggested Phase 3: tiny transformer with attention heatmap.

Quality expectations:

* Preserve the working Phase 1 app.
* Keep the code readable.
* Keep math comments clear.
* Do not introduce unnecessary dependencies.
* Favor educational clarity over raw performance.

At the end, report:

* files modified,
* neural model added,
* how to use it,
* limitations,
* suggested Phase 3 improvements.

