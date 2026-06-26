(function (global) {
  "use strict";

  var NGramModel = global.TextGoblinNGram.NGramModel;
  var TinyNeuralTextModel = global.TextGoblinNeural.TinyNeuralTextModel;
  var TinyTransformerTextModel = global.TextGoblinTransformer.TinyTransformerTextModel;
  var runNeuralTinyReductionCheck = global.TextGoblinNeural.runTinyReductionCheck;
  var runTransformerTinyReductionCheck = global.TextGoblinTransformer.runTinyReductionCheck;
  var entropy = global.TextGoblinNGram.entropy;
  var charts = global.TextGoblinCharts;
  var ui = global.TextGoblinUI;

  var CORPORA = {
    shakespeare: [
      "To be, or not to be, that is the question:",
      "Whether 'tis nobler in the mind to suffer",
      "The slings and arrows of outrageous fortune,",
      "Or to take arms against a sea of troubles",
      "And by opposing end them. To die, to sleep;",
      "No more; and by a sleep to say we end",
      "The heart-ache and the thousand natural shocks",
      "That flesh is heir to: 'tis a consummation",
      "Devoutly to be wish'd."
    ].join("\n"),
    procian: [
      "Every dawn in Procian Yard, the robots polish their brass intentions.",
      "They feed warm tokens into the furnace and listen for courteous sparks.",
      "Deployment goblins wear clean aprons and count backwards from seven.",
      "At noon the tree museum opens its glass leaves for inspection.",
      "Macaroni art is filed by checksum, color, and degree of wobble.",
      "No one ships a poem until the kettle sings twice and the lantern blinks.",
      "When logs grow restless, the operators braid them into quiet ribbons.",
      "By moonset, every button is labeled, every hinge thanked, and every token tucked into bed."
    ].join("\n"),
    carol: [
      "Marley was dead: to begin with. There is no doubt whatever about that. The register of his burial was signed by the clergyman, the clerk, the undertaker, and the chief mourner.",
      "Scrooge signed it. And Scrooge's name was good upon Change, for anything he chose to put his hand to. Old Marley was as dead as a door-nail.",
      "Mind! I don't mean to say that I know, of my own knowledge, what there is particularly dead about a door-nail. I might have been inclined, myself, to regard a coffin-nail as the deadest piece of ironmongery in the trade.",
      "But the wisdom of our ancestors is in the simile; and my unhallowed hands shall not disturb it, or the country's done for. You will therefore permit me to repeat, emphatically, that Marley was as dead as a door-nail.",
      "Scrooge knew he was dead? Of course he did. How could it be otherwise? Scrooge and he were partners for I don't know how many years.",
      "Scrooge was his sole executor, his sole administrator, his sole assign, his sole residuary legatee, his sole friend, and sole mourner.",
      "And even Scrooge was not so dreadfully cut up by the sad event, but that he was an excellent man of business on the very day of the funeral, and solemnised it with an undoubted bargain.",
      "The mention of Marley's funeral brings me back to the point I started from. There is no doubt that Marley was dead.",
      "This must be distinctly understood, or nothing wonderful can come of the story I am going to relate.",
      "Scrooge never painted out Old Marley's name. There it stood, years afterwards, above the warehouse door: Scrooge and Marley.",
      "The firm was known as Scrooge and Marley. Sometimes people new to the business called Scrooge Scrooge, and sometimes Marley, but he answered to both names. It was all the same to him.",
      "Oh! But he was a tight-fisted hand at the grindstone, Scrooge! a squeezing, wrenching, grasping, scraping, clutching, covetous old sinner!",
      "Hard and sharp as flint, from which no steel had ever struck out generous fire; secret, and self-contained, and solitary as an oyster.",
      "The cold within him froze his old features, nipped his pointed nose, shrivelled his cheek, stiffened his gait; made his eyes red, his thin lips blue; and spoke out shrewdly in his grating voice.",
      "A frosty rime was on his head, and on his eyebrows, and his wiry chin. He carried his own low temperature always about with him.",
      "External heat and cold had little influence on Scrooge. No warmth could warm, no wintry weather chill him.",
      "No wind that blew was bitterer than he, no falling snow was more intent upon its purpose, no pelting rain less open to entreaty.",
      "Foul weather didn't know where to have him. The heaviest rain, and snow, and hail, and sleet, could boast of the advantage over him in only one respect.",
      "They often came down handsomely, and Scrooge never did."
    ].join("\n")
  };

  var CORPUS_META = {
    shakespeare: {
      size: "tiny",
      label: "Tiny Shakespeare sample",
      guidance: "Tiny corpora train quickly but produce brittle, repetitive output. They are good for seeing the mechanics clearly."
    },
    procian: {
      size: "tiny",
      label: "Tiny Procian sample",
      guidance: "Tiny corpora train quickly and make style shifts obvious, but generated text can overfit and loop."
    },
    carol: {
      size: "medium",
      label: "Medium Christmas Carol excerpt",
      guidance: "Medium corpora train slower, but they provide more repeated patterns, richer punctuation, and more textlike statistics."
    },
    custom: {
      size: "custom",
      label: "Custom text",
      guidance: "Custom corpora depend on what you paste. More clean text usually gives better statistics, but training takes longer."
    }
  };

  var CHECKPOINT_EPOCHS = [0, 1, 3, 6, 12];

  var refs = {};
  var activeTab = "ngram";
  var ngramModel = new NGramModel(2);
  var neuralModel = new TinyNeuralTextModel({
    contextLength: 8,
    hiddenSize: 16,
    embeddingSize: 6
  });
  var transformerModel = new TinyTransformerTextModel({
    contextLength: 8,
    embeddingSize: 8,
    feedForwardSize: 16
  });
  var lastNgramGeneration = null;
  var lastNeuralGeneration = null;
  var lastTransformerGeneration = null;
  var neuralCheckpointSamples = [];
  var transformerCheckpointSamples = [];
  var neuralRunning = false;
  var neuralAnimationId = 0;
  var transformerRunning = false;
  var transformerAnimationId = 0;
  var neuralTinyReductionCheck = null;
  var transformerTinyReductionCheck = null;
  var corpusRevision = 0;
  var neuralCorpusRevision = -1;
  var transformerCorpusRevision = -1;

  function $(id) {
    return document.getElementById(id);
  }

  function clampInteger(value, min, max, fallback) {
    var parsed = Number.parseInt(value, 10);
    if (!Number.isFinite(parsed)) {
      return fallback;
    }
    return Math.min(max, Math.max(min, parsed));
  }

  function clampFloat(value, min, max, fallback) {
    var parsed = Number.parseFloat(value);
    if (!Number.isFinite(parsed)) {
      return fallback;
    }
    return Math.min(max, Math.max(min, parsed));
  }

  function getSettings() {
    return {
      order: clampInteger(refs.orderSelect.value, 1, 5, 2),
      length: clampInteger(refs.lengthInput.value, 1, 2000, 240),
      temperature: clampFloat(refs.temperatureSlider.value, 0.1, 2.5, 1),
      topK: clampInteger(refs.topKInput.value, 0, 50, 0),
      seed: refs.seedInput.value,
      neuralContextLength: clampInteger(refs.neuralContextSelect.value, 2, 24, 8),
      hiddenSize: clampInteger(refs.hiddenSizeSelect.value, 4, 64, 16),
      learningRate: clampFloat(refs.learningRateInput.value, 0.001, 1, 0.05),
      batchSize: clampInteger(refs.batchSizeInput.value, 1, 128, 24),
      transformerContextLength: clampInteger(refs.transformerContextSelect.value, 4, 32, 8),
      transformerEmbeddingSize: clampInteger(refs.transformerEmbeddingSelect.value, 4, 32, 8),
      transformerLearningRate: clampFloat(refs.transformerLearningRateInput.value, 0.0005, 0.5, 0.03),
      transformerBatchSize: clampInteger(refs.transformerBatchSizeInput.value, 1, 96, 12)
    };
  }

  function getInspectorContext() {
    var settings = getSettings();
    var explicit = refs.contextInput.value;
    if (explicit.length > 0) {
      return explicit;
    }
    return settings.seed.slice(-settings.order);
  }

  function updateCorpusGuide() {
    var key = refs.corpusSelect.value;
    var meta = CORPUS_META[key] || CORPUS_META.custom;
    var charCount = refs.corpusText ? refs.corpusText.value.length : 0;
    refs.corpusSizeBadge.textContent = meta.size;
    refs.corpusSizeBadge.className = "size-badge " + meta.size;
    refs.corpusGuidance.textContent = meta.guidance + " Current text: " + ui.formatNumber(charCount) + " characters.";
  }

  function markCorpusChanged() {
    corpusRevision += 1;
  }

  function seededRandom(seedText) {
    var seed = 2166136261;
    String(seedText || "text-goblin").split("").forEach(function (char) {
      seed ^= char.charCodeAt(0);
      seed = Math.imul(seed, 16777619);
    });

    return function () {
      seed = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      seed ^= seed + Math.imul(seed ^ (seed >>> 7), 61 | seed);
      return ((seed ^ (seed >>> 14)) >>> 0) / 4294967296;
    };
  }

  function checkpointSampleLength(settings) {
    return Math.min(settings.length, 180);
  }

  function hasCheckpoint(samples, epoch) {
    return samples.some(function (sample) {
      return sample.epoch === epoch;
    });
  }

  function upsertCheckpointSample(samples, sample) {
    var next = samples.filter(function (existing) {
      return existing.epoch !== sample.epoch;
    });
    next.push(sample);
    next.sort(function (a, b) {
      return a.epoch - b.epoch;
    });
    return next;
  }

  function captureNeuralCheckpoint(epoch, stats) {
    if (!neuralModel.isReady() || hasCheckpoint(neuralCheckpointSamples, epoch)) {
      return false;
    }

    var settings = getSettings();
    var currentStats = stats || neuralModel.getStats();
    var generated = neuralModel.generate(settings.seed, checkpointSampleLength(settings), {
      temperature: settings.temperature,
      randomSource: seededRandom("neural-live-checkpoint-" + settings.seed)
    });

    neuralCheckpointSamples = upsertCheckpointSample(neuralCheckpointSamples, {
      epoch: epoch,
      loss: currentStats.currentLoss,
      text: generated.text
    });
    return true;
  }

  function captureTransformerCheckpoint(epoch, stats) {
    if (!transformerModel.isReady() || hasCheckpoint(transformerCheckpointSamples, epoch)) {
      return false;
    }

    var settings = getSettings();
    var currentStats = stats || transformerModel.getStats();
    var generated = transformerModel.generate(settings.seed, checkpointSampleLength(settings), {
      temperature: settings.temperature,
      randomSource: seededRandom("transformer-live-checkpoint-" + settings.seed)
    });

    transformerCheckpointSamples = upsertCheckpointSample(transformerCheckpointSamples, {
      epoch: epoch,
      loss: currentStats.currentLoss,
      text: generated.text
    });
    return true;
  }

  function captureNeuralMilestones() {
    if (!neuralModel.isReady()) {
      return false;
    }

    var stats = neuralModel.getStats();
    var changed = false;
    CHECKPOINT_EPOCHS.forEach(function (epoch) {
      if (epoch <= stats.epoch && captureNeuralCheckpoint(epoch, stats)) {
        changed = true;
      }
    });
    return changed;
  }

  function captureTransformerMilestones() {
    if (!transformerModel.isReady()) {
      return false;
    }

    var stats = transformerModel.getStats();
    var changed = false;
    CHECKPOINT_EPOCHS.forEach(function (epoch) {
      if (epoch <= stats.epoch && captureTransformerCheckpoint(epoch, stats)) {
        changed = true;
      }
    });
    return changed;
  }

  function setActiveTab(tabName) {
    activeTab = tabName;
    ["ngram", "neural", "transformer", "compare"].forEach(function (name) {
      refs["tab" + capitalize(name)].classList.toggle("active", name === tabName);
      refs[name + "Pane"].classList.toggle("active", name === tabName);
      refs[name + "Controls"].classList.toggle("active", name === tabName);
    });
    renderAllViews();
  }

  function capitalize(value) {
    return value.charAt(0).toUpperCase() + value.slice(1);
  }

  function populateContextList() {
    ui.clear(refs.contextList);
    ngramModel.getKnownContexts(160)
      .filter(function (item) {
        return item.context.length > 0 && !/[\r\n]/.test(item.context);
      })
      .forEach(function (item) {
        var option = document.createElement("option");
        option.value = item.context;
        option.label = ui.formatContext(item.context) + " (" + item.count + ")";
        refs.contextList.appendChild(option);
      });
  }

  function trainNgramModel() {
    var settings = getSettings();
    var text = refs.corpusText.value;

    ngramModel = new NGramModel(settings.order);
    ngramModel.train(text, settings.order);
    lastNgramGeneration = null;
    refs.generatedText.textContent = "";
    populateContextList();
    renderNgramViews();

    if (text.trim().length === 0) {
      ui.setStatus(refs.statusLine, "Add corpus text, then train again.");
      return;
    }

    ui.setStatus(
      refs.statusLine,
      "Trained order " + settings.order + " n-gram on " + ui.formatNumber(text.length) + " characters."
    );
  }

  function resetNeuralModel() {
    stopNeuralTraining();
    var settings = getSettings();
    neuralModel = new TinyNeuralTextModel({
      contextLength: settings.neuralContextLength,
      hiddenSize: settings.hiddenSize,
      embeddingSize: 6
    });
    neuralModel.resetForTraining(refs.corpusText.value, {
      contextLength: settings.neuralContextLength,
      hiddenSize: settings.hiddenSize,
      embeddingSize: 6
    });
    neuralCorpusRevision = corpusRevision;
    lastNeuralGeneration = null;
    neuralCheckpointSamples = [];
    refs.neuralGeneratedText.textContent = "";
    neuralTinyReductionCheck = runNeuralTinyReductionCheck();
    captureNeuralCheckpoint(0);
    renderNeuralViews();

    var stats = neuralModel.getStats();
    if (!neuralModel.isReady()) {
      ui.setStatus(refs.statusLine, "Neural model reset, but the corpus is too small for training examples.");
      return;
    }

    ui.setStatus(
      refs.statusLine,
      "Reset neural model with " + ui.formatNumber(stats.examples) + " examples and " + stats.vocabularySize + " characters in its vocabulary."
    );
  }

  function ensureNeuralReady() {
    var settings = getSettings();
    var stats = neuralModel.getStats();
    if (
      stats.characters !== refs.corpusText.value.length ||
      neuralCorpusRevision !== corpusRevision ||
      stats.contextLength !== settings.neuralContextLength ||
      stats.hiddenSize !== settings.hiddenSize ||
      !stats.vocabularySize
    ) {
      resetNeuralModel();
    }
    return neuralModel.isReady();
  }

  function resetTransformerModel() {
    stopTransformerTraining();
    var settings = getSettings();
    transformerModel = new TinyTransformerTextModel({
      contextLength: settings.transformerContextLength,
      embeddingSize: settings.transformerEmbeddingSize,
      feedForwardSize: settings.transformerEmbeddingSize * 2
    });
    transformerModel.resetForTraining(refs.corpusText.value, {
      contextLength: settings.transformerContextLength,
      embeddingSize: settings.transformerEmbeddingSize,
      feedForwardSize: settings.transformerEmbeddingSize * 2
    });
    transformerCorpusRevision = corpusRevision;
    lastTransformerGeneration = null;
    transformerCheckpointSamples = [];
    refs.transformerGeneratedText.textContent = "";
    transformerTinyReductionCheck = runTransformerTinyReductionCheck();
    captureTransformerCheckpoint(0);
    renderTransformerViews();

    var stats = transformerModel.getStats();
    if (!transformerModel.isReady()) {
      ui.setStatus(refs.statusLine, "Transformer reset, but the corpus is too small for training examples.");
      return;
    }

    ui.setStatus(
      refs.statusLine,
      "Reset transformer with " + ui.formatNumber(stats.examples) + " examples, " + stats.contextLength + " context positions, and " + stats.embeddingSize + "-wide embeddings."
    );
  }

  function ensureTransformerReady() {
    var settings = getSettings();
    var stats = transformerModel.getStats();
    if (
      stats.characters !== refs.corpusText.value.length ||
      transformerCorpusRevision !== corpusRevision ||
      stats.contextLength !== settings.transformerContextLength ||
      stats.embeddingSize !== settings.transformerEmbeddingSize ||
      !stats.vocabularySize
    ) {
      resetTransformerModel();
    }
    return transformerModel.isReady();
  }

  function renderAllViews() {
    if (activeTab === "ngram") {
      renderNgramViews();
    } else if (activeTab === "neural") {
      renderNeuralViews();
    } else if (activeTab === "transformer") {
      renderTransformerViews();
    } else {
      renderCompareViews();
    }
  }

  function renderNgramViews() {
    var settings = getSettings();
    var context = getInspectorContext();
    var probabilityInfo = ngramModel.getProbabilities(context);

    ui.renderStats(refs.statsGrid, ngramModel.getStats());
    ui.renderSeedContext(refs.seedContext, settings.seed, settings.order);
    charts.renderProbabilityChart(refs.probabilityChart, probabilityInfo, 14);
    ui.renderPredictions(refs.topPredictions, probabilityInfo, 9);
    ui.renderChecks(refs.checksList, buildNgramChecks(probabilityInfo, settings, lastNgramGeneration));
  }

  function buildNgramChecks(probabilityInfo, settings, generation) {
    var stats = ngramModel.getStats();
    var checks = [];

    if (stats.characters === 0) {
      return [
        {
          status: "warn",
          title: "Corpus is empty",
          detail: "The model needs at least one character before it can learn probabilities."
        }
      ];
    }

    if (stats.characters < settings.order + 2) {
      checks.push({
        status: "warn",
        title: "Corpus is tiny",
        detail: "Training works, but there are too few examples for interesting predictions."
      });
    } else {
      checks.push({
        status: "pass",
        title: "Corpus has enough characters to train",
        detail: "The selected order has at least a few next-character examples."
      });
    }

    var sum = probabilityInfo.probabilitySum;
    checks.push({
      status: Math.abs(sum - 1) < 0.000001 && probabilityInfo.probabilities.length > 0 ? "pass" : "fail",
      title: "Probabilities sum to 1",
      detail: "Current context uses " + ui.formatContext(probabilityInfo.usedContext) + " with sum " + sum.toFixed(6) + "."
    });

    checks.push({
      status: probabilityInfo.backedOff ? "warn" : "pass",
      title: probabilityInfo.backedOff ? "Context used backoff" : "Context was found",
      detail: probabilityInfo.backedOff
        ? "The requested context was unseen, so the model used " + ui.formatContext(probabilityInfo.usedContext) + " instead."
        : "The requested context has learned next-character counts."
    });

    if (probabilityInfo.probabilities.length > 1) {
      var low = ngramModel.getAdjustedDistribution(probabilityInfo.requestedContext, 0.4, settings.topK);
      var high = ngramModel.getAdjustedDistribution(probabilityInfo.requestedContext, 1.8, settings.topK);
      checks.push({
        status: high.entropy >= low.entropy ? "pass" : "warn",
        title: "Temperature changes randomness",
        detail: "Entropy shifts from " + entropy(low.probabilities).toFixed(3) + " to " + entropy(high.probabilities).toFixed(3) + " for this context."
      });
    } else {
      checks.push({
        status: "warn",
        title: "Temperature has little effect here",
        detail: "This context has only one possible next character."
      });
    }

    if (generation) {
      checks.push({
        status: generation.generated.length === generation.requestedLength ? "pass" : "warn",
        title: "Generation length checked",
        detail: "Requested " + generation.requestedLength + " characters and produced " + generation.generated.length + "."
      });
    }

    return checks;
  }

  function generateNgramText() {
    if (ngramModel.getStats().characters === 0) {
      trainNgramModel();
    }

    var settings = getSettings();
    lastNgramGeneration = ngramModel.generate(settings.seed, settings.length, {
      temperature: settings.temperature,
      topK: settings.topK
    });

    ui.renderGeneratedText(
      refs.generatedText,
      lastNgramGeneration.seed,
      lastNgramGeneration.generated,
      settings.order,
      true
    );

    ui.renderTemperatureComparisons(
      refs.temperatureComparisons,
      buildNgramTemperatureComparisons(settings),
      settings.order
    );

    renderNgramViews();
    ui.setStatus(
      refs.statusLine,
      "Generated " + lastNgramGeneration.generated.length + " n-gram characters at temperature " + settings.temperature.toFixed(1) + "."
    );
  }

  function buildNgramTemperatureComparisons(settings) {
    if (ngramModel.getStats().characters === 0) {
      return [];
    }

    var comparisonLength = Math.min(settings.length, 160);
    return [0.3, 1.0, 1.8].map(function (temperature) {
      var result = ngramModel.generate(settings.seed, comparisonLength, {
        temperature: temperature,
        topK: settings.topK
      });
      return {
        temperature: temperature,
        seed: result.seed,
        generated: result.generated
      };
    });
  }

  function stepNeuralBatch() {
    if (!ensureNeuralReady()) {
      renderNeuralViews();
      ui.setStatus(refs.statusLine, "The neural model needs a corpus with at least two unique characters.");
      return;
    }

    var settings = getSettings();
    var result = neuralModel.stepBatch(settings.batchSize, settings.learningRate);
    captureNeuralMilestones();
    renderNeuralViews();
    ui.setStatus(refs.statusLine, "Stepped one neural batch. Eval loss: " + formatLoss(result.loss) + ".");
  }

  function trainNeuralEpoch() {
    if (!ensureNeuralReady()) {
      renderNeuralViews();
      ui.setStatus(refs.statusLine, "The neural model needs a larger corpus before it can train.");
      return;
    }

    var settings = getSettings();
    var result = neuralModel.trainEpoch(settings.learningRate, settings.batchSize);
    captureNeuralMilestones();
    renderNeuralViews();
    ui.setStatus(refs.statusLine, "Trained one neural epoch across " + result.batches + " batches. Eval loss: " + formatLoss(result.loss) + ".");
  }

  function toggleNeuralTraining() {
    if (neuralRunning) {
      stopNeuralTraining();
      ui.setStatus(refs.statusLine, "Paused neural training.");
      return;
    }

    if (!ensureNeuralReady()) {
      renderNeuralViews();
      ui.setStatus(refs.statusLine, "The neural model needs a corpus with at least two unique characters.");
      return;
    }

    neuralRunning = true;
    refs.neuralTrainPauseButton.textContent = "Pause";
    ui.setStatus(refs.statusLine, "Training neural batches...");
    neuralAnimationId = window.requestAnimationFrame(neuralTrainingTick);
  }

  function stopNeuralTraining() {
    neuralRunning = false;
    refs.neuralTrainPauseButton.textContent = "Train";
    if (neuralAnimationId) {
      window.cancelAnimationFrame(neuralAnimationId);
      neuralAnimationId = 0;
    }
  }

  function neuralTrainingTick() {
    if (!neuralRunning) {
      return;
    }

    var settings = getSettings();
    for (var step = 0; step < 2; step += 1) {
      neuralModel.stepBatch(settings.batchSize, settings.learningRate);
    }
    captureNeuralMilestones();
    renderNeuralViews();
    neuralAnimationId = window.requestAnimationFrame(neuralTrainingTick);
  }

  function renderNeuralViews() {
    var stats = neuralModel.getStats();
    var settings = getSettings();
    var view = neuralModel.getCurrentView();
    var inspectContext = view ? view.context : settings.seed.slice(-stats.contextLength || -settings.neuralContextLength);
    var probabilityInfo = neuralModel.getProbabilityInfo(inspectContext, settings.temperature);

    ui.renderGenericStats(refs.neuralStatsGrid, [
      {
        label: "Characters",
        value: ui.formatNumber(stats.characters)
      },
      {
        label: "Vocabulary",
        value: ui.formatNumber(stats.vocabularySize)
      },
      {
        label: "Examples",
        value: ui.formatNumber(stats.examples)
      },
      {
        label: "Hidden size",
        value: ui.formatNumber(stats.hiddenSize)
      }
    ]);

    refs.lossValue.textContent = formatLoss(stats.currentLoss);
    refs.epochValue.textContent = "Epoch " + stats.epoch;
    refs.batchValue.textContent = "Batch " + stats.batch;
    refs.trainingProgress.firstElementChild.style.width = (stats.progress * 100).toFixed(2) + "%";
    refs.weightChangeBadge.textContent = stats.lastWeightChange > 0
      ? "Weights changed " + stats.lastWeightChange.toExponential(2)
      : "No step yet";
    refs.weightChangeBadge.classList.toggle("active", stats.lastWeightChange > 0);
    ui.renderLossChart(refs.lossChart, neuralModel.lossHistory);

    if (view) {
      ui.renderTokenStrip(refs.neuralContextTokens, view.contextChars);
      refs.targetChar.textContent = charts.formatChar(view.target || "");
      refs.predictedChar.textContent = charts.formatChar(view.predictedChar || "");
      ui.renderVectorHeatmap(refs.embeddingHeatmap, view.input, {
        label: "embedding",
        maxItems: 64
      });
      ui.renderVectorHeatmap(refs.hiddenHeatmap, view.hidden, {
        label: "hidden",
        maxItems: 64
      });
    } else {
      ui.renderTokenStrip(refs.neuralContextTokens, []);
      refs.targetChar.textContent = "-";
      refs.predictedChar.textContent = "-";
      ui.renderVectorHeatmap(refs.embeddingHeatmap, [], {});
      ui.renderVectorHeatmap(refs.hiddenHeatmap, [], {});
    }

    charts.renderProbabilityChart(refs.neuralProbabilityChart, probabilityInfo, 14);
    ui.renderPredictions(refs.neuralTopPredictions, probabilityInfo, 9);
    ui.renderChecks(refs.neuralChecksList, buildNeuralChecks(probabilityInfo, stats, lastNeuralGeneration));
    ui.renderWhatChanged(refs.neuralWhatChanged, buildWhatChanged("neural", neuralModel, probabilityInfo, stats, lastNeuralGeneration));
    ui.renderCheckpointSamples(refs.neuralCheckpointSamples, neuralCheckpointSamples);
  }

  function buildNeuralChecks(probabilityInfo, stats, generation) {
    var checks = [];

    if (stats.characters === 0) {
      return [
        {
          status: "warn",
          title: "Corpus is empty",
          detail: "The neural model needs text before it can build a vocabulary."
        }
      ];
    }

    checks.push({
      status: neuralModel.isReady() ? "pass" : "warn",
      title: "Training examples are available",
      detail: neuralModel.isReady()
        ? stats.examples + " context-target examples are ready."
        : "Use a corpus with at least two unique characters."
    });

    checks.push({
      status: Math.abs(probabilityInfo.probabilitySum - 1) < 0.000001 && probabilityInfo.probabilities.length > 0 ? "pass" : "fail",
      title: "Output probabilities sum to 1",
      detail: "Softmax sum is " + probabilityInfo.probabilitySum.toFixed(6) + "."
    });

    checks.push({
      status: probabilityInfo.probabilities.length === stats.vocabularySize && stats.vocabularySize > 0 ? "pass" : "fail",
      title: "Output shape matches vocabulary",
      detail: "Output has " + probabilityInfo.probabilities.length + " probabilities for " + stats.vocabularySize + " characters."
    });

    checks.push({
      status: Number.isFinite(stats.currentLoss) ? "pass" : "warn",
      title: "Loss is finite",
      detail: Number.isFinite(stats.currentLoss)
        ? "Eval loss is " + formatLoss(stats.currentLoss) + "."
        : "Run a training step to produce a finite loss."
    });

    if (neuralTinyReductionCheck) {
      checks.push({
        status: neuralTinyReductionCheck.ok ? "pass" : "warn",
        title: "Tiny repeated sample can learn",
        detail: "Loss moved from " + formatLoss(neuralTinyReductionCheck.before) + " to " + formatLoss(neuralTinyReductionCheck.after) + "."
      });
    }

    if (generation) {
      checks.push({
        status: generation.generated.length === generation.requestedLength ? "pass" : "warn",
        title: "Generation works after training",
        detail: "Requested " + generation.requestedLength + " characters and produced " + generation.generated.length + "."
      });
    }

    return checks;
  }

  function generateNeuralText() {
    if (!ensureNeuralReady()) {
      renderNeuralViews();
      ui.setStatus(refs.statusLine, "The neural model needs a trainable corpus before generation.");
      return;
    }

    var settings = getSettings();
    lastNeuralGeneration = neuralModel.generate(settings.seed, settings.length, {
      temperature: settings.temperature
    });

    ui.renderGeneratedText(
      refs.neuralGeneratedText,
      lastNeuralGeneration.seed,
      lastNeuralGeneration.generated,
      neuralModel.getStats().contextLength,
      true
    );

    renderNeuralViews();
    ui.setStatus(
      refs.statusLine,
      "Generated " + lastNeuralGeneration.generated.length + " neural characters at temperature " + settings.temperature.toFixed(1) + "."
    );
  }

  function buildNeuralCheckpoints() {
    if (!ensureNeuralReady()) {
      renderNeuralViews();
      ui.setStatus(refs.statusLine, "The neural model needs a trainable corpus before checkpoint samples.");
      return;
    }

    var settings = getSettings();
    var sampleLength = Math.min(settings.length, 180);
    var checkpointModel = new TinyNeuralTextModel({
      contextLength: settings.neuralContextLength,
      hiddenSize: settings.hiddenSize,
      embeddingSize: 6
    });
    checkpointModel.resetForTraining(refs.corpusText.value, {
      contextLength: settings.neuralContextLength,
      hiddenSize: settings.hiddenSize,
      embeddingSize: 6
    });

    var currentEpoch = 0;
    neuralCheckpointSamples = CHECKPOINT_EPOCHS.map(function (targetEpoch) {
      while (currentEpoch < targetEpoch) {
        checkpointModel.trainEpoch(settings.learningRate, settings.batchSize);
        currentEpoch += 1;
      }
      var generated = checkpointModel.generate(settings.seed, sampleLength, {
        temperature: settings.temperature,
        randomSource: seededRandom("neural-checkpoint-" + settings.seed)
      });
      return {
        epoch: targetEpoch,
        loss: checkpointModel.currentLoss,
        text: generated.text
      };
    });

    renderNeuralViews();
    ui.setStatus(refs.statusLine, "Built neural checkpoint samples for 0, 1, 3, 6, and 12 epochs.");
  }

  function stepTransformerBatch() {
    if (!ensureTransformerReady()) {
      renderTransformerViews();
      ui.setStatus(refs.statusLine, "The transformer needs a corpus with at least two unique characters.");
      return;
    }

    var settings = getSettings();
    var result = transformerModel.stepBatch(settings.transformerBatchSize, settings.transformerLearningRate);
    captureTransformerMilestones();
    renderTransformerViews();
    ui.setStatus(refs.statusLine, "Stepped one transformer batch. Eval loss: " + formatLoss(result.loss) + ".");
  }

  function trainTransformerEpoch() {
    if (!ensureTransformerReady()) {
      renderTransformerViews();
      ui.setStatus(refs.statusLine, "The transformer needs a larger corpus before it can train.");
      return;
    }

    var settings = getSettings();
    var result = transformerModel.trainEpoch(settings.transformerLearningRate, settings.transformerBatchSize);
    captureTransformerMilestones();
    renderTransformerViews();
    ui.setStatus(refs.statusLine, "Trained one transformer epoch across " + result.batches + " batches. Eval loss: " + formatLoss(result.loss) + ".");
  }

  function toggleTransformerTraining() {
    if (transformerRunning) {
      stopTransformerTraining();
      ui.setStatus(refs.statusLine, "Paused transformer training.");
      return;
    }

    if (!ensureTransformerReady()) {
      renderTransformerViews();
      ui.setStatus(refs.statusLine, "The transformer needs a corpus with at least two unique characters.");
      return;
    }

    transformerRunning = true;
    refs.transformerTrainPauseButton.textContent = "Pause";
    ui.setStatus(refs.statusLine, "Training transformer batches...");
    transformerAnimationId = window.requestAnimationFrame(transformerTrainingTick);
  }

  function stopTransformerTraining() {
    transformerRunning = false;
    if (refs.transformerTrainPauseButton) {
      refs.transformerTrainPauseButton.textContent = "Train";
    }
    if (transformerAnimationId) {
      window.cancelAnimationFrame(transformerAnimationId);
      transformerAnimationId = 0;
    }
  }

  function transformerTrainingTick() {
    if (!transformerRunning) {
      return;
    }

    var settings = getSettings();
    transformerModel.stepBatch(settings.transformerBatchSize, settings.transformerLearningRate);
    captureTransformerMilestones();
    renderTransformerViews();
    transformerAnimationId = window.requestAnimationFrame(transformerTrainingTick);
  }

  function renderTransformerViews() {
    var stats = transformerModel.getStats();
    var settings = getSettings();
    var view = transformerModel.getCurrentView();
    var inspectContext = view ? view.context : settings.seed.slice(-stats.contextLength || -settings.transformerContextLength);
    var probabilityInfo = transformerModel.getProbabilityInfo(inspectContext, settings.temperature);
    var selectedIndex = clampInteger(
      refs.attentionPositionSelect.value,
      0,
      Math.max(0, stats.contextLength - 1),
      Math.max(0, stats.contextLength - 1)
    );

    ui.renderGenericStats(refs.transformerStatsGrid, [
      {
        label: "Characters",
        value: ui.formatNumber(stats.characters)
      },
      {
        label: "Vocabulary",
        value: ui.formatNumber(stats.vocabularySize)
      },
      {
        label: "Context",
        value: ui.formatNumber(stats.contextLength)
      },
      {
        label: "Embedding",
        value: ui.formatNumber(stats.embeddingSize)
      }
    ]);

    refs.transformerLossValue.textContent = formatLoss(stats.currentLoss);
    refs.transformerEpochValue.textContent = "Epoch " + stats.epoch;
    refs.transformerBatchValue.textContent = "Batch " + stats.batch;
    refs.transformerTrainingProgress.firstElementChild.style.width = (stats.progress * 100).toFixed(2) + "%";
    refs.transformerWeightChangeBadge.textContent = stats.lastWeightChange > 0
      ? "Weights changed " + stats.lastWeightChange.toExponential(2)
      : "No step yet";
    refs.transformerWeightChangeBadge.classList.toggle("active", stats.lastWeightChange > 0);
    ui.renderLossChart(refs.transformerLossChart, transformerModel.lossHistory);

    if (view) {
      selectedIndex = Math.min(view.contextChars.length - 1, selectedIndex);
      ui.renderTokenStrip(refs.transformerContextTokens, view.contextChars);
      refs.transformerTargetChar.textContent = charts.formatChar(view.target || "");
      refs.transformerPredictedChar.textContent = charts.formatChar(view.predictedChar || "");
      ui.renderAttentionPositionOptions(refs.attentionPositionSelect, view.contextChars, selectedIndex);
      ui.renderAttentionHeatmap(refs.attentionHeatmap, view.contextChars, view.attentionRows, selectedIndex);
      ui.renderAttentionDistribution(
        refs.attentionDistribution,
        view.contextChars,
        view.attentionRows[selectedIndex] || []
      );

      var queryStart = selectedIndex * stats.embeddingSize;
      ui.renderVectorHeatmap(refs.queryHeatmap, Array.from(view.queries).slice(queryStart, queryStart + stats.embeddingSize), {
        label: "query",
        maxItems: 32
      });
      ui.renderVectorHeatmap(refs.valueHeatmap, Array.from(view.values).slice(queryStart, queryStart + stats.embeddingSize), {
        label: "value",
        maxItems: 32
      });
    } else {
      ui.renderTokenStrip(refs.transformerContextTokens, []);
      refs.transformerTargetChar.textContent = "-";
      refs.transformerPredictedChar.textContent = "-";
      ui.renderAttentionPositionOptions(refs.attentionPositionSelect, [], 0);
      ui.renderAttentionHeatmap(refs.attentionHeatmap, [], [], 0);
      ui.renderAttentionDistribution(refs.attentionDistribution, [], []);
      ui.renderVectorHeatmap(refs.queryHeatmap, [], {});
      ui.renderVectorHeatmap(refs.valueHeatmap, [], {});
    }

    charts.renderProbabilityChart(refs.transformerProbabilityChart, probabilityInfo, 14);
    ui.renderPredictions(refs.transformerTopPredictions, probabilityInfo, 9);
    ui.renderChecks(refs.transformerChecksList, buildTransformerChecks(probabilityInfo, stats, view, lastTransformerGeneration));
    ui.renderWhatChanged(refs.transformerWhatChanged, buildWhatChanged("transformer", transformerModel, probabilityInfo, stats, lastTransformerGeneration));
    ui.renderCheckpointSamples(refs.transformerCheckpointSamples, transformerCheckpointSamples);
  }

  function buildTransformerChecks(probabilityInfo, stats, view, generation) {
    var checks = [];

    if (stats.characters === 0) {
      return [
        {
          status: "warn",
          title: "Corpus is empty",
          detail: "The transformer needs text before it can build a vocabulary."
        }
      ];
    }

    checks.push({
      status: transformerModel.isReady() ? "pass" : "warn",
      title: "Training examples are available",
      detail: transformerModel.isReady()
        ? stats.examples + " context-target examples are ready."
        : "Use a corpus with at least two unique characters."
    });

    checks.push({
      status: Math.abs(probabilityInfo.probabilitySum - 1) < 0.000001 && probabilityInfo.probabilities.length > 0 ? "pass" : "fail",
      title: "Output probabilities sum to 1",
      detail: "Softmax sum is " + probabilityInfo.probabilitySum.toFixed(6) + "."
    });

    checks.push({
      status: probabilityInfo.probabilities.length === stats.vocabularySize && stats.vocabularySize > 0 ? "pass" : "fail",
      title: "Output shape matches vocabulary",
      detail: "Output has " + probabilityInfo.probabilities.length + " probabilities for " + stats.vocabularySize + " characters."
    });

    if (view && view.attentionRows && view.attentionRows.length) {
      var sums = view.attentionRows.map(function (row) {
        return row.reduce(function (total, value) {
          return total + value;
        }, 0);
      });
      var worst = sums.reduce(function (max, value) {
        return Math.max(max, Math.abs(value - 1));
      }, 0);
      checks.push({
        status: worst < 0.000001 ? "pass" : "fail",
        title: "Attention rows sum to 1",
        detail: "Largest row-sum error is " + worst.toExponential(2) + "."
      });
    } else {
      checks.push({
        status: "warn",
        title: "Attention is not available yet",
        detail: "Reset the transformer with a trainable corpus."
      });
    }

    checks.push({
      status: Number.isFinite(stats.currentLoss) ? "pass" : "warn",
      title: "Loss is finite",
      detail: Number.isFinite(stats.currentLoss)
        ? "Eval loss is " + formatLoss(stats.currentLoss) + "."
        : "Run a training step to produce a finite loss."
    });

    if (transformerTinyReductionCheck) {
      checks.push({
        status: transformerTinyReductionCheck.ok ? "pass" : "warn",
        title: "Tiny repeated sample can learn",
        detail: "Loss moved from " + formatLoss(transformerTinyReductionCheck.before) + " to " + formatLoss(transformerTinyReductionCheck.after) + "."
      });
    }

    if (generation) {
      checks.push({
        status: generation.generated.length === generation.requestedLength ? "pass" : "warn",
        title: "Generation works after training",
        detail: "Requested " + generation.requestedLength + " characters and produced " + generation.generated.length + "."
      });
    }

    return checks;
  }

  function generateTransformerText() {
    if (!ensureTransformerReady()) {
      renderTransformerViews();
      ui.setStatus(refs.statusLine, "The transformer needs a trainable corpus before generation.");
      return;
    }

    var settings = getSettings();
    lastTransformerGeneration = transformerModel.generate(settings.seed, settings.length, {
      temperature: settings.temperature
    });

    ui.renderGeneratedText(
      refs.transformerGeneratedText,
      lastTransformerGeneration.seed,
      lastTransformerGeneration.generated,
      transformerModel.getStats().contextLength,
      true
    );

    renderTransformerViews();
    ui.setStatus(
      refs.statusLine,
      "Generated " + lastTransformerGeneration.generated.length + " transformer characters at temperature " + settings.temperature.toFixed(1) + "."
    );
  }

  function buildTransformerCheckpoints() {
    if (!ensureTransformerReady()) {
      renderTransformerViews();
      ui.setStatus(refs.statusLine, "The transformer needs a trainable corpus before checkpoint samples.");
      return;
    }

    var settings = getSettings();
    var sampleLength = Math.min(settings.length, 180);
    var checkpointModel = new TinyTransformerTextModel({
      contextLength: settings.transformerContextLength,
      embeddingSize: settings.transformerEmbeddingSize,
      feedForwardSize: settings.transformerEmbeddingSize * 2
    });
    checkpointModel.resetForTraining(refs.corpusText.value, {
      contextLength: settings.transformerContextLength,
      embeddingSize: settings.transformerEmbeddingSize,
      feedForwardSize: settings.transformerEmbeddingSize * 2
    });

    var currentEpoch = 0;
    transformerCheckpointSamples = CHECKPOINT_EPOCHS.map(function (targetEpoch) {
      while (currentEpoch < targetEpoch) {
        checkpointModel.trainEpoch(settings.transformerLearningRate, settings.transformerBatchSize);
        currentEpoch += 1;
      }
      var generated = checkpointModel.generate(settings.seed, sampleLength, {
        temperature: settings.temperature,
        randomSource: seededRandom("transformer-checkpoint-" + settings.seed)
      });
      return {
        epoch: targetEpoch,
        loss: checkpointModel.currentLoss,
        text: generated.text
      };
    });

    renderTransformerViews();
    ui.setStatus(refs.statusLine, "Built transformer checkpoint samples for 0, 1, 3, 6, and 12 epochs.");
  }

  function buildWhatChanged(modelName, model, probabilityInfo, stats, generation) {
    if (!stats || stats.batch === 0) {
      return [];
    }

    var initialLoss = model.lossHistory && model.lossHistory.length ? model.lossHistory[0] : null;
    var currentLoss = stats.currentLoss;
    var top = probabilityInfo.probabilities[0];
    var lossDetail = Number.isFinite(initialLoss) && Number.isFinite(currentLoss)
      ? "Eval loss moved from " + formatLoss(initialLoss) + " to " + formatLoss(currentLoss) + "."
      : "The model has begun updating weights from examples.";
    var topDetail = top
      ? "For the current context, the top next character is " + charts.formatChar(top.char) + " at " + charts.percent(top.probability) + "."
      : "The output distribution will sharpen as training sees repeated patterns.";

    return [
      {
        title: "Loss dropped",
        detail: lossDetail + " Lower loss means the true next character is receiving more probability."
      },
      {
        title: "Probabilities sharpened",
        detail: topDetail + " Training pushes likely choices above unlikely ones."
      },
      {
        title: "Sequences improved",
        detail: "Common character runs, spaces, punctuation, and repeated local patterns become easier for the " + modelName + " model to predict."
      },
      {
        title: "Output became more corpus-like",
        detail: generation
          ? "The latest generated sample should better echo the corpus rhythm and character habits."
          : "Generate text or build checkpoints to compare samples as training progresses."
      }
    ];
  }

  function renderCompareViews() {
    if (!refs.compareNgramOutput.textContent) {
      refs.compareNgramOutput.textContent = "Generate a comparison to see n-gram output.";
    }
    if (!refs.compareNeuralOutput.textContent) {
      refs.compareNeuralOutput.textContent = "Train or generate with the neural model to see its output.";
    }
    if (!refs.compareTransformerOutput.textContent) {
      refs.compareTransformerOutput.textContent = "Train or generate with the transformer to see its output.";
    }
  }

  function generateComparison() {
    if (ngramModel.getStats().characters === 0) {
      trainNgramModel();
    }
    ensureNeuralReady();
    ensureTransformerReady();

    var settings = getSettings();
    var ngramResult = ngramModel.generate(settings.seed, settings.length, {
      temperature: settings.temperature,
      topK: settings.topK
    });
    var neuralResult = neuralModel.generate(settings.seed, settings.length, {
      temperature: settings.temperature
    });
    var transformerResult = transformerModel.generate(settings.seed, settings.length, {
      temperature: settings.temperature
    });

    refs.compareNgramOutput.textContent = ngramResult.text;
    refs.compareNeuralOutput.textContent = neuralResult.text || "Neural model is not ready.";
    refs.compareTransformerOutput.textContent = transformerResult.text || "Transformer model is not ready.";
    ui.setStatus(refs.statusLine, "Generated three-model comparison.");
  }

  function formatLoss(value) {
    if (!Number.isFinite(value)) {
      return "-";
    }
    if (value >= 10) {
      return value.toFixed(2);
    }
    return value.toFixed(4);
  }

  function resetApp() {
    stopNeuralTraining();
    stopTransformerTraining();
    refs.corpusSelect.value = "shakespeare";
    refs.corpusText.value = CORPORA.shakespeare;
    refs.orderSelect.value = "2";
    refs.lengthInput.value = "240";
    refs.temperatureSlider.value = "1";
    refs.temperatureValue.value = "1.0";
    refs.topKInput.value = "0";
    refs.seedInput.value = "To be";
    refs.contextInput.value = "";
    refs.neuralContextSelect.value = "8";
    refs.hiddenSizeSelect.value = "16";
    refs.learningRateInput.value = "0.05";
    refs.batchSizeInput.value = "24";
    refs.transformerContextSelect.value = "8";
    refs.transformerEmbeddingSelect.value = "8";
    refs.transformerLearningRateInput.value = "0.03";
    refs.transformerBatchSizeInput.value = "12";
    refs.compareNgramOutput.textContent = "";
    refs.compareNeuralOutput.textContent = "";
    refs.compareTransformerOutput.textContent = "";
    neuralCheckpointSamples = [];
    transformerCheckpointSamples = [];
    markCorpusChanged();
    updateCorpusGuide();
    ui.renderTemperatureComparisons(refs.temperatureComparisons, [], 2);
    trainNgramModel();
    resetNeuralModel();
    resetTransformerModel();
    setActiveTab("ngram");
  }

  function syncTemperatureLabel() {
    refs.temperatureValue.value = Number(refs.temperatureSlider.value).toFixed(1);
  }

  function bindEvents() {
    refs.corpusSelect.addEventListener("change", function () {
      if (refs.corpusSelect.value !== "custom") {
        refs.corpusText.value = CORPORA[refs.corpusSelect.value];
      }
      markCorpusChanged();
      updateCorpusGuide();
      trainNgramModel();
      resetNeuralModel();
      resetTransformerModel();
    });

    refs.corpusText.addEventListener("input", function () {
      refs.corpusSelect.value = "custom";
      markCorpusChanged();
      updateCorpusGuide();
      stopNeuralTraining();
      stopTransformerTraining();
      lastNeuralGeneration = null;
      lastTransformerGeneration = null;
      neuralCheckpointSamples = [];
      transformerCheckpointSamples = [];
      refs.neuralGeneratedText.textContent = "";
      refs.transformerGeneratedText.textContent = "";
      renderAllViews();
    });

    refs.orderSelect.addEventListener("change", function () {
      refs.contextInput.value = "";
      trainNgramModel();
    });

    refs.neuralContextSelect.addEventListener("change", resetNeuralModel);
    refs.hiddenSizeSelect.addEventListener("change", resetNeuralModel);
    refs.transformerContextSelect.addEventListener("change", resetTransformerModel);
    refs.transformerEmbeddingSelect.addEventListener("change", resetTransformerModel);

    refs.temperatureSlider.addEventListener("input", function () {
      syncTemperatureLabel();
      renderAllViews();
    });

    refs.topKInput.addEventListener("input", renderAllViews);
    refs.seedInput.addEventListener("input", function () {
      refs.contextInput.value = "";
      renderAllViews();
    });
    refs.contextInput.addEventListener("input", renderNgramViews);

    refs.trainButton.addEventListener("click", trainNgramModel);
    refs.generateButton.addEventListener("click", generateNgramText);
    refs.resetButton.addEventListener("click", resetApp);

    refs.neuralResetButton.addEventListener("click", resetNeuralModel);
    refs.neuralTrainPauseButton.addEventListener("click", toggleNeuralTraining);
    refs.neuralStepButton.addEventListener("click", stepNeuralBatch);
    refs.neuralEpochButton.addEventListener("click", trainNeuralEpoch);
    refs.neuralGenerateButton.addEventListener("click", generateNeuralText);
    refs.neuralCheckpointButton.addEventListener("click", buildNeuralCheckpoints);
    refs.neuralCheckpointPanelButton.addEventListener("click", buildNeuralCheckpoints);

    refs.transformerResetButton.addEventListener("click", resetTransformerModel);
    refs.transformerTrainPauseButton.addEventListener("click", toggleTransformerTraining);
    refs.transformerStepButton.addEventListener("click", stepTransformerBatch);
    refs.transformerEpochButton.addEventListener("click", trainTransformerEpoch);
    refs.transformerGenerateButton.addEventListener("click", generateTransformerText);
    refs.transformerCheckpointButton.addEventListener("click", buildTransformerCheckpoints);
    refs.transformerCheckpointPanelButton.addEventListener("click", buildTransformerCheckpoints);
    refs.attentionPositionSelect.addEventListener("change", renderTransformerViews);

    refs.compareGenerateButton.addEventListener("click", generateComparison);

    refs.tabNgram.addEventListener("click", function () {
      setActiveTab("ngram");
    });
    refs.tabNeural.addEventListener("click", function () {
      setActiveTab("neural");
    });
    refs.tabTransformer.addEventListener("click", function () {
      setActiveTab("transformer");
    });
    refs.tabCompare.addEventListener("click", function () {
      setActiveTab("compare");
    });
  }

  function collectRefs() {
    [
      "corpusSelect",
      "corpusSizeBadge",
      "corpusGuidance",
      "corpusText",
      "orderSelect",
      "lengthInput",
      "temperatureSlider",
      "temperatureValue",
      "topKInput",
      "seedInput",
      "trainButton",
      "generateButton",
      "resetButton",
      "statusLine",
      "statsGrid",
      "seedContext",
      "contextInput",
      "contextList",
      "probabilityChart",
      "topPredictions",
      "generatedText",
      "temperatureComparisons",
      "checksList",
      "tabNgram",
      "tabNeural",
      "tabTransformer",
      "tabCompare",
      "ngramPane",
      "neuralPane",
      "transformerPane",
      "comparePane",
      "ngramControls",
      "neuralControls",
      "transformerControls",
      "compareControls",
      "neuralContextSelect",
      "hiddenSizeSelect",
      "learningRateInput",
      "batchSizeInput",
      "neuralResetButton",
      "neuralTrainPauseButton",
      "neuralStepButton",
      "neuralEpochButton",
      "neuralGenerateButton",
      "neuralCheckpointButton",
      "neuralCheckpointPanelButton",
      "neuralStatsGrid",
      "trainingProgress",
      "lossChart",
      "lossValue",
      "epochValue",
      "batchValue",
      "weightChangeBadge",
      "neuralContextTokens",
      "targetChar",
      "predictedChar",
      "embeddingHeatmap",
      "hiddenHeatmap",
      "neuralProbabilityChart",
      "neuralTopPredictions",
      "neuralGeneratedText",
      "neuralWhatChanged",
      "neuralCheckpointSamples",
      "neuralChecksList",
      "transformerContextSelect",
      "transformerEmbeddingSelect",
      "transformerLearningRateInput",
      "transformerBatchSizeInput",
      "transformerResetButton",
      "transformerTrainPauseButton",
      "transformerStepButton",
      "transformerEpochButton",
      "transformerGenerateButton",
      "transformerCheckpointButton",
      "transformerCheckpointPanelButton",
      "transformerStatsGrid",
      "transformerTrainingProgress",
      "transformerLossChart",
      "transformerLossValue",
      "transformerEpochValue",
      "transformerBatchValue",
      "transformerWeightChangeBadge",
      "transformerContextTokens",
      "transformerTargetChar",
      "transformerPredictedChar",
      "attentionPositionSelect",
      "attentionHeatmap",
      "attentionDistribution",
      "queryHeatmap",
      "valueHeatmap",
      "transformerProbabilityChart",
      "transformerTopPredictions",
      "transformerGeneratedText",
      "transformerWhatChanged",
      "transformerCheckpointSamples",
      "transformerChecksList",
      "compareGenerateButton",
      "compareNgramOutput",
      "compareNeuralOutput",
      "compareTransformerOutput"
    ].forEach(function (id) {
      refs[id] = $(id);
    });
  }

  function init() {
    collectRefs();
    bindEvents();
    resetApp();
  }

  document.addEventListener("DOMContentLoaded", init);
})(window);
