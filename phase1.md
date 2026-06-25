You are working in an empty or nearly empty repository.

Build Phase 1 of an educational “Tiny Text Goblin” app.

Goal:
Create a self-contained browser app that teaches next-character prediction using a simple character-level n-gram model. This is the first step toward understanding language models before adding neural networks or attention.

The app should let a user:

1. load or edit a small text corpus,
2. train a simple character-level n-gram predictor,
3. inspect what the model learned,
4. generate text from the learned statistics,
5. compare generated output at different randomness settings.

Technical constraints:

* Browser app using plain HTML, CSS, and JavaScript.
* No backend.
* No build step if possible.
* No external APIs.
* No heavy frameworks.
* It should run by opening index.html or by using a trivial static server.
* Keep the code readable and educational.

Important:
Do not implement a neural network in Phase 1.
Do not implement a transformer yet.
This phase is about making next-character prediction understandable using counts and probabilities.

Core idea:
Given a context of N previous characters, learn the probability distribution of the next character.

Example:
If the corpus contains many examples where “th” is followed by “e”, then after context “th” the model should assign high probability to “e”.

Files:
Create a clean structure such as:

* index.html
* styles.css
* js/app.js
* js/ngram.js
* js/ui.js
* js/charts.js if needed
* corpora/shakespeare_sample.txt
* corpora/procian_sample.txt
* README.md

Corpora:
Include two small built-in sample corpora:

1. shakespeare_sample.txt

   * use a short public-domain Shakespeare excerpt or a small hand-selected Shakespeare-like sample.
2. procian_sample.txt

   * create an intentionally odd, whimsical, fake corpus in a consistent style.
   * It can include themes like robots, token furnaces, deployment goblins, tree museums, macaroni art, and strange operational rituals.
   * Keep it clean and non-offensive.
   * The point is to show that the same model learns different style from different data.

Also provide a text area so the user can paste or edit their own corpus.

Model requirements:
Implement a character-level n-gram model manually.

Controls:

* Select corpus: Shakespeare / Procian / custom text
* N-gram order selector: 1, 2, 3, 4, 5
* Train button
* Reset button
* Seed text input
* Generate button
* Generated length input
* Temperature slider
* Optional top-k selector

Display:

* Show corpus statistics:

  * number of characters
  * number of unique characters
  * number of unique contexts
  * selected n-gram order
* Show a selected context and the learned next-character probabilities.
* Show the top likely next characters for the current seed context.
* Show generated text.
* Show how generation changes with temperature.

Visualization:
Add simple educational visualizations:

* a probability bar chart for next-character choices from the current context,
* highlighted seed context,
* generated characters appearing one at a time if animation is easy.

Educational explanation panel:
Explain in plain English:

* what a character is,
* what a context is,
* what an n-gram is,
* how counting creates probabilities,
* why this can generate text,
* why it has no understanding,
* why higher n-gram order can sound more locally plausible but may also get stuck or overfit.

Validation:
Add simple self-checks:

* after training, common contexts have probability distributions that sum to approximately 1,
* generation produces the requested number of characters,
* changing temperature affects randomness,
* empty or tiny corpora are handled gracefully.

README:
Explain:

* what the app demonstrates,
* how to run it,
* how n-gram prediction works,
* how to use the controls,
* how Shakespeare vs Procian corpora differ,
* why this is a useful stepping stone toward neural language models,
* limitations.

Quality expectations:

* The app must actually run.
* Avoid placeholder stubs.
* Keep the UI simple but pleasant.
* Make the educational explanation clear.
* Favor clarity over polish.
* Do not over-engineer.

At the end, report:

* files created,
* how to run it,
* what works,
* limitations,
* suggested Phase 2: neural next-character predictor.

