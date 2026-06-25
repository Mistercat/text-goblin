(function (global) {
  "use strict";

  function clampNumber(value, min, max, fallback) {
    var parsed = Number(value);
    if (!Number.isFinite(parsed)) {
      return fallback;
    }
    return Math.min(max, Math.max(min, parsed));
  }

  function zeros(length) {
    return new Float64Array(length);
  }

  function randomWeight(scale) {
    return (Math.random() * 2 - 1) * scale;
  }

  function softmax(logits) {
    var max = -Infinity;
    for (var index = 0; index < logits.length; index += 1) {
      if (logits[index] > max) {
        max = logits[index];
      }
    }

    var values = new Float64Array(logits.length);
    var total = 0;
    for (var valueIndex = 0; valueIndex < logits.length; valueIndex += 1) {
      var value = Math.exp(logits[valueIndex] - max);
      values[valueIndex] = value;
      total += value;
    }

    if (total === 0) {
      return values;
    }

    for (var probIndex = 0; probIndex < values.length; probIndex += 1) {
      values[probIndex] /= total;
    }

    return values;
  }

  function argMax(values) {
    var bestIndex = 0;
    var bestValue = -Infinity;
    for (var index = 0; index < values.length; index += 1) {
      if (values[index] > bestValue) {
        bestValue = values[index];
        bestIndex = index;
      }
    }
    return bestIndex;
  }

  function probabilityEntries(vocabulary, probabilities) {
    return Array.from(probabilities)
      .map(function (probability, index) {
        return {
          char: vocabulary[index],
          count: null,
          probability: probability
        };
      })
      .sort(function (a, b) {
        if (b.probability !== a.probability) {
          return b.probability - a.probability;
        }
        return a.char.localeCompare(b.char);
      });
  }

  function adjustedProbabilities(probabilities, temperature) {
    var temp = clampNumber(temperature, 0.05, 5, 1);
    var adjusted = new Float64Array(probabilities.length);
    var total = 0;

    for (var index = 0; index < probabilities.length; index += 1) {
      var value = Math.pow(Math.max(probabilities[index], 1e-12), 1 / temp);
      adjusted[index] = value;
      total += value;
    }

    if (total === 0) {
      return adjusted;
    }

    for (var probIndex = 0; probIndex < adjusted.length; probIndex += 1) {
      adjusted[probIndex] /= total;
    }

    return adjusted;
  }

  function average(values) {
    if (!values.length) {
      return 0;
    }
    return values.reduce(function (sum, value) {
      return sum + value;
    }, 0) / values.length;
  }

  class TinyNeuralTextModel {
    constructor(options) {
      var settings = options || {};
      this.contextLength = Math.round(clampNumber(settings.contextLength, 2, 24, 8));
      this.hiddenSize = Math.round(clampNumber(settings.hiddenSize, 4, 64, 16));
      this.embeddingSize = Math.round(clampNumber(settings.embeddingSize, 2, 16, 6));
      this.reset();
    }

    reset() {
      this.text = "";
      this.vocabulary = [];
      this.charToIndex = new Map();
      this.padChar = "";
      this.examples = [];
      this.exampleCursor = 0;
      this.epoch = 0;
      this.batchCount = 0;
      this.currentLoss = null;
      this.batchLoss = null;
      this.lossHistory = [];
      this.lastExample = null;
      this.lastWeightChange = 0;
      this.embeddings = zeros(0);
      this.W1 = zeros(0);
      this.b1 = zeros(0);
      this.W2 = zeros(0);
      this.b2 = zeros(0);
    }

    resetForTraining(text, options) {
      var settings = options || {};
      this.contextLength = Math.round(clampNumber(settings.contextLength, 2, 24, this.contextLength));
      this.hiddenSize = Math.round(clampNumber(settings.hiddenSize, 4, 64, this.hiddenSize));
      this.embeddingSize = Math.round(clampNumber(settings.embeddingSize, 2, 16, this.embeddingSize));
      this.reset();
      this.text = String(text || "");
      this._buildVocabulary();
      this._buildExamples();
      this._initializeWeights();
      this.currentLoss = this.examples.length ? this.evaluateLoss(Math.min(24, this.examples.length)) : null;
      this.batchLoss = this.currentLoss;
      if (this.currentLoss !== null) {
        this.lossHistory.push(this.currentLoss);
      }
      return this;
    }

    isReady() {
      return this.vocabulary.length > 1 && this.examples.length > 0;
    }

    _buildVocabulary() {
      var unique = new Set(this.text.split(""));
      this.vocabulary = Array.from(unique).sort(function (a, b) {
        return a.localeCompare(b);
      });
      this.charToIndex = new Map();
      this.vocabulary.forEach(function (char, index) {
        this.charToIndex.set(char, index);
      }, this);
      this.padChar = this.charToIndex.has(" ") ? " " : (this.vocabulary[0] || "");
    }

    _buildExamples() {
      this.examples = [];
      for (var index = 0; index < this.text.length; index += 1) {
        var context = this.text.slice(Math.max(0, index - this.contextLength), index);
        this.examples.push({
          context: context,
          target: this.text[index]
        });
      }
    }

    _initializeWeights() {
      var vocabSize = this.vocabulary.length;
      var inputSize = this.contextLength * this.embeddingSize;
      this.embeddings = zeros(vocabSize * this.embeddingSize);
      this.W1 = zeros(inputSize * this.hiddenSize);
      this.b1 = zeros(this.hiddenSize);
      this.W2 = zeros(this.hiddenSize * vocabSize);
      this.b2 = zeros(vocabSize);

      var embeddingScale = 0.2;
      for (var emb = 0; emb < this.embeddings.length; emb += 1) {
        this.embeddings[emb] = randomWeight(embeddingScale);
      }

      var w1Scale = Math.sqrt(2 / Math.max(1, inputSize + this.hiddenSize));
      for (var w1 = 0; w1 < this.W1.length; w1 += 1) {
        this.W1[w1] = randomWeight(w1Scale);
      }

      var w2Scale = Math.sqrt(2 / Math.max(1, this.hiddenSize + vocabSize));
      for (var w2 = 0; w2 < this.W2.length; w2 += 1) {
        this.W2[w2] = randomWeight(w2Scale);
      }
    }

    _indexForChar(char) {
      if (this.charToIndex.has(char)) {
        return this.charToIndex.get(char);
      }
      return this.charToIndex.get(this.padChar) || 0;
    }

    contextToChars(context) {
      var chars = String(context || "").split("");
      if (chars.length > this.contextLength) {
        chars = chars.slice(-this.contextLength);
      }
      while (chars.length < this.contextLength) {
        chars.unshift(this.padChar);
      }
      return chars;
    }

    contextToIndices(context) {
      return this.contextToChars(context).map(function (char) {
        return this._indexForChar(char);
      }, this);
    }

    forward(context) {
      var indices = Array.isArray(context) ? context.slice() : this.contextToIndices(context);
      return this.forwardFromIndices(indices);
    }

    forwardFromIndices(indices) {
      var vocabSize = this.vocabulary.length;
      var inputSize = this.contextLength * this.embeddingSize;
      var input = zeros(inputSize);
      var hiddenRaw = zeros(this.hiddenSize);
      var hidden = zeros(this.hiddenSize);
      var logits = zeros(vocabSize);

      for (var position = 0; position < this.contextLength; position += 1) {
        var charIndex = indices[position] || 0;
        for (var embIndex = 0; embIndex < this.embeddingSize; embIndex += 1) {
          input[position * this.embeddingSize + embIndex] = this.embeddings[charIndex * this.embeddingSize + embIndex];
        }
      }

      for (var hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
        var hiddenValue = this.b1[hiddenIndex];
        for (var inputIndex = 0; inputIndex < inputSize; inputIndex += 1) {
          hiddenValue += input[inputIndex] * this.W1[inputIndex * this.hiddenSize + hiddenIndex];
        }
        hiddenRaw[hiddenIndex] = hiddenValue;
        hidden[hiddenIndex] = Math.tanh(hiddenValue);
      }

      for (var outIndex = 0; outIndex < vocabSize; outIndex += 1) {
        var logit = this.b2[outIndex];
        for (var hiddenOut = 0; hiddenOut < this.hiddenSize; hiddenOut += 1) {
          logit += hidden[hiddenOut] * this.W2[hiddenOut * vocabSize + outIndex];
        }
        logits[outIndex] = logit;
      }

      var probabilities = softmax(logits);
      var predictedIndex = probabilities.length ? argMax(probabilities) : 0;

      return {
        indices: indices,
        contextChars: indices.map(function (index) {
          return this.vocabulary[index] || "";
        }, this),
        input: input,
        hiddenRaw: hiddenRaw,
        hidden: hidden,
        logits: logits,
        probabilities: probabilities,
        predictedIndex: predictedIndex,
        predictedChar: this.vocabulary[predictedIndex] || "",
        probabilityEntries: probabilityEntries(this.vocabulary, probabilities),
        probabilitySum: Array.from(probabilities).reduce(function (sum, value) {
          return sum + value;
        }, 0)
      };
    }

    trainExample(example, learningRate) {
      if (!this.isReady()) {
        return {
          loss: NaN
        };
      }

      var lr = clampNumber(learningRate, 0.001, 2, 0.08);
      var targetIndex = this._indexForChar(example.target);
      var indices = this.contextToIndices(example.context);
      var forward = this.forwardFromIndices(indices);
      var vocabSize = this.vocabulary.length;
      var inputSize = this.contextLength * this.embeddingSize;
      var probability = Math.max(forward.probabilities[targetIndex], 1e-12);
      var loss = -Math.log(probability);
      var dLogits = zeros(vocabSize);

      for (var outIndex = 0; outIndex < vocabSize; outIndex += 1) {
        dLogits[outIndex] = forward.probabilities[outIndex];
      }
      dLogits[targetIndex] -= 1;

      var dHidden = zeros(this.hiddenSize);
      var dHiddenRaw = zeros(this.hiddenSize);
      var dInput = zeros(inputSize);

      for (var hiddenIndex = 0; hiddenIndex < this.hiddenSize; hiddenIndex += 1) {
        var hiddenGradient = 0;
        for (var outputIndex = 0; outputIndex < vocabSize; outputIndex += 1) {
          hiddenGradient += dLogits[outputIndex] * this.W2[hiddenIndex * vocabSize + outputIndex];
        }
        dHidden[hiddenIndex] = hiddenGradient;
        dHiddenRaw[hiddenIndex] = hiddenGradient * (1 - forward.hidden[hiddenIndex] * forward.hidden[hiddenIndex]);
      }

      for (var inputIndex = 0; inputIndex < inputSize; inputIndex += 1) {
        var inputGradient = 0;
        for (var hiddenInput = 0; hiddenInput < this.hiddenSize; hiddenInput += 1) {
          inputGradient += dHiddenRaw[hiddenInput] * this.W1[inputIndex * this.hiddenSize + hiddenInput];
        }
        dInput[inputIndex] = inputGradient;
      }

      var changeTotal = 0;
      var changeCount = 0;

      function applyDelta(array, index, delta) {
        array[index] -= delta;
        changeTotal += Math.abs(delta);
        changeCount += 1;
      }

      for (var hiddenOut = 0; hiddenOut < this.hiddenSize; hiddenOut += 1) {
        for (var out = 0; out < vocabSize; out += 1) {
          applyDelta(this.W2, hiddenOut * vocabSize + out, lr * forward.hidden[hiddenOut] * dLogits[out]);
        }
      }

      for (var biasOut = 0; biasOut < vocabSize; biasOut += 1) {
        applyDelta(this.b2, biasOut, lr * dLogits[biasOut]);
      }

      for (var inputW = 0; inputW < inputSize; inputW += 1) {
        for (var hiddenW = 0; hiddenW < this.hiddenSize; hiddenW += 1) {
          applyDelta(this.W1, inputW * this.hiddenSize + hiddenW, lr * forward.input[inputW] * dHiddenRaw[hiddenW]);
        }
      }

      for (var hiddenBias = 0; hiddenBias < this.hiddenSize; hiddenBias += 1) {
        applyDelta(this.b1, hiddenBias, lr * dHiddenRaw[hiddenBias]);
      }

      for (var position = 0; position < this.contextLength; position += 1) {
        var charIndex = indices[position];
        for (var embIndex = 0; embIndex < this.embeddingSize; embIndex += 1) {
          applyDelta(
            this.embeddings,
            charIndex * this.embeddingSize + embIndex,
            lr * dInput[position * this.embeddingSize + embIndex]
          );
        }
      }

      this.lastWeightChange = changeCount ? changeTotal / changeCount : 0;
      this.lastExample = {
        context: example.context,
        contextChars: forward.contextChars,
        target: example.target,
        targetIndex: targetIndex,
        predictedChar: forward.predictedChar,
        loss: loss,
        probabilities: forward.probabilities,
        probabilityEntries: forward.probabilityEntries,
        hidden: forward.hidden,
        input: forward.input
      };

      return {
        loss: loss,
        forward: forward
      };
    }

    _recordEvaluationLoss(sampleCount) {
      var loss = this.evaluateLoss(Math.min(sampleCount, this.examples.length));
      this.currentLoss = loss;
      if (Number.isFinite(loss)) {
        this.lossHistory.push(loss);
        if (this.lossHistory.length > 80) {
          this.lossHistory.shift();
        }
      }
      return loss;
    }

    stepBatch(batchSize, learningRate, options) {
      var settings = options || {};
      var size = Math.round(clampNumber(batchSize, 1, 256, 24));
      if (!this.isReady()) {
        this.currentLoss = null;
        this.batchLoss = null;
        return {
          loss: null,
          batchLoss: null,
          trained: 0
        };
      }

      var losses = [];
      for (var count = 0; count < size; count += 1) {
        var example = this.examples[this.exampleCursor];
        var result = this.trainExample(example, learningRate);
        if (Number.isFinite(result.loss)) {
          losses.push(result.loss);
        }

        this.exampleCursor += 1;
        if (this.exampleCursor >= this.examples.length) {
          this.exampleCursor = 0;
          this.epoch += 1;
        }
      }

      this.batchCount += 1;
      this.batchLoss = average(losses);
      if (settings.recordLoss === false) {
        return {
          loss: this.currentLoss,
          batchLoss: this.batchLoss,
          trained: losses.length
        };
      }

      this._recordEvaluationLoss(128);

      return {
        loss: this.currentLoss,
        batchLoss: this.batchLoss,
        trained: losses.length
      };
    }

    trainEpoch(learningRate, batchSize) {
      if (!this.isReady()) {
        return {
          loss: null,
          batches: 0
        };
      }

      var targetExamples = this.examples.length;
      var trained = 0;
      var batches = 0;
      var losses = [];
      var size = Math.round(clampNumber(batchSize, 1, 256, 24));

      while (trained < targetExamples) {
        var stepSize = Math.min(size, targetExamples - trained);
        var result = this.stepBatch(stepSize, learningRate, {
          recordLoss: false
        });
        trained += result.trained;
        batches += 1;
        if (Number.isFinite(result.batchLoss)) {
          losses.push(result.batchLoss);
        }
      }

      this.batchLoss = average(losses);
      this._recordEvaluationLoss(128);
      return {
        loss: this.currentLoss,
        batchLoss: this.batchLoss,
        batches: batches
      };
    }

    evaluateLoss(sampleCount) {
      if (!this.vocabulary.length || !this.examples.length) {
        return null;
      }

      var count = Math.min(this.examples.length, Math.round(clampNumber(sampleCount, 1, 500, 64)));
      var total = 0;
      for (var index = 0; index < count; index += 1) {
        var example = this.examples[index];
        var targetIndex = this._indexForChar(example.target);
        var forward = this.forward(example.context);
        total += -Math.log(Math.max(forward.probabilities[targetIndex], 1e-12));
      }
      return total / count;
    }

    getProbabilityInfo(context, temperature) {
      if (!this.vocabulary.length) {
        return {
          requestedContext: String(context || ""),
          usedContext: "",
          backedOff: false,
          probabilities: [],
          probabilitySum: 0,
          totalCount: 0
        };
      }

      var forward = this.forward(context);
      var probs = temperature === undefined
        ? forward.probabilities
        : adjustedProbabilities(forward.probabilities, temperature);
      var entries = probabilityEntries(this.vocabulary, probs);
      var sum = Array.from(probs).reduce(function (total, value) {
        return total + value;
      }, 0);

      return {
        requestedContext: String(context || ""),
        usedContext: forward.contextChars.join(""),
        backedOff: false,
        probabilities: entries,
        probabilitySum: sum,
        totalCount: this.vocabulary.length
      };
    }

    sampleNext(context, temperature, randomSource) {
      if (!this.vocabulary.length) {
        return "";
      }

      var random = typeof randomSource === "function" ? randomSource : Math.random;
      var forward = this.forward(context);
      var probs = adjustedProbabilities(forward.probabilities, temperature);
      var target = random();
      var cumulative = 0;

      for (var index = 0; index < probs.length; index += 1) {
        cumulative += probs[index];
        if (target <= cumulative || index === probs.length - 1) {
          return this.vocabulary[index];
        }
      }

      return this.vocabulary[probs.length - 1] || "";
    }

    generate(seed, length, options) {
      var settings = options || {};
      var requestedLength = Math.round(clampNumber(length, 0, 3000, 120));
      var running = String(seed || "");
      var generated = "";

      for (var index = 0; index < requestedLength; index += 1) {
        var next = this.sampleNext(running.slice(-this.contextLength), settings.temperature, settings.randomSource);
        if (!next) {
          break;
        }
        generated += next;
        running += next;
      }

      return {
        seed: String(seed || ""),
        generated: generated,
        text: String(seed || "") + generated,
        requestedLength: requestedLength
      };
    }

    getCurrentView(context) {
      if (!this.vocabulary.length) {
        return null;
      }

      var example = this.lastExample || this.examples[this.exampleCursor] || {
        context: context || "",
        target: ""
      };
      var inspectContext = context === undefined ? example.context : context;
      var forward = this.forward(inspectContext);
      return {
        context: inspectContext,
        contextChars: forward.contextChars,
        target: example.target,
        predictedChar: forward.predictedChar,
        probabilityEntries: forward.probabilityEntries,
        probabilitySum: forward.probabilitySum,
        hidden: forward.hidden,
        input: forward.input,
        loss: this.currentLoss
      };
    }

    getStats() {
      return {
        characters: this.text.length,
        vocabularySize: this.vocabulary.length,
        examples: this.examples.length,
        contextLength: this.contextLength,
        hiddenSize: this.hiddenSize,
        embeddingSize: this.embeddingSize,
        epoch: this.epoch,
        batch: this.batchCount,
        progress: this.examples.length ? this.exampleCursor / this.examples.length : 0,
        currentLoss: this.currentLoss,
        batchLoss: this.batchLoss,
        lastWeightChange: this.lastWeightChange
      };
    }
  }

  function runTinyReductionCheck() {
    var tiny = new TinyNeuralTextModel({
      contextLength: 2,
      hiddenSize: 8,
      embeddingSize: 4
    });
    tiny.resetForTraining("abababababababababab", {
      contextLength: 2,
      hiddenSize: 8,
      embeddingSize: 4
    });
    var before = tiny.evaluateLoss(12);
    for (var epoch = 0; epoch < 6; epoch += 1) {
      tiny.trainEpoch(0.12, 8);
    }
    var after = tiny.evaluateLoss(12);
    return {
      before: before,
      after: after,
      ok: Number.isFinite(before) && Number.isFinite(after) && after < before
    };
  }

  global.TextGoblinNeural = {
    TinyNeuralTextModel: TinyNeuralTextModel,
    runTinyReductionCheck: runTinyReductionCheck
  };
})(typeof window !== "undefined" ? window : globalThis);
