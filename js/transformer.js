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

  function softmax(values) {
    var max = -Infinity;
    for (var index = 0; index < values.length; index += 1) {
      if (values[index] > max) {
        max = values[index];
      }
    }

    var output = new Float64Array(values.length);
    var total = 0;
    for (var valueIndex = 0; valueIndex < values.length; valueIndex += 1) {
      var value = Math.exp(values[valueIndex] - max);
      output[valueIndex] = value;
      total += value;
    }

    if (total === 0) {
      return output;
    }

    for (var probIndex = 0; probIndex < output.length; probIndex += 1) {
      output[probIndex] /= total;
    }

    return output;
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

  function average(values) {
    if (!values.length) {
      return 0;
    }
    return values.reduce(function (sum, value) {
      return sum + value;
    }, 0) / values.length;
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

  function rowSum(matrix, row, width) {
    var total = 0;
    for (var col = 0; col < width; col += 1) {
      total += matrix[row * width + col];
    }
    return total;
  }

  function attentionRows(matrix, length) {
    var rows = [];
    for (var row = 0; row < length; row += 1) {
      var values = [];
      for (var col = 0; col < length; col += 1) {
        values.push(matrix[row * length + col]);
      }
      rows.push(values);
    }
    return rows;
  }

  class TinyTransformerTextModel {
    constructor(options) {
      var settings = options || {};
      this.contextLength = Math.round(clampNumber(settings.contextLength, 4, 32, 8));
      this.embeddingSize = Math.round(clampNumber(settings.embeddingSize, 4, 32, 8));
      this.feedForwardSize = Math.round(clampNumber(settings.feedForwardSize, 8, 96, this.embeddingSize * 2));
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
      this.tokenEmbeddings = zeros(0);
      this.positionEmbeddings = zeros(0);
      this.Wq = zeros(0);
      this.Wk = zeros(0);
      this.Wv = zeros(0);
      this.Wff1 = zeros(0);
      this.bff1 = zeros(0);
      this.Wout = zeros(0);
      this.bout = zeros(0);
    }

    resetForTraining(text, options) {
      var settings = options || {};
      this.contextLength = Math.round(clampNumber(settings.contextLength, 4, 32, this.contextLength));
      this.embeddingSize = Math.round(clampNumber(settings.embeddingSize, 4, 32, this.embeddingSize));
      this.feedForwardSize = Math.round(clampNumber(settings.feedForwardSize, 8, 96, this.embeddingSize * 2));
      this.reset();
      this.text = String(text || "");
      this._buildVocabulary();
      this._buildExamples();
      this._initializeWeights();
      this.currentLoss = this.examples.length ? this.evaluateLoss(Math.min(16, this.examples.length)) : null;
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
        this.examples.push({
          context: this.text.slice(Math.max(0, index - this.contextLength), index),
          target: this.text[index]
        });
      }
    }

    _initializeWeights() {
      var vocabSize = this.vocabulary.length;
      var dim = this.embeddingSize;
      var ff = this.feedForwardSize;
      this.tokenEmbeddings = zeros(vocabSize * dim);
      this.positionEmbeddings = zeros(this.contextLength * dim);
      this.Wq = zeros(dim * dim);
      this.Wk = zeros(dim * dim);
      this.Wv = zeros(dim * dim);
      this.Wff1 = zeros(dim * ff);
      this.bff1 = zeros(ff);
      this.Wout = zeros(ff * vocabSize);
      this.bout = zeros(vocabSize);

      for (var token = 0; token < this.tokenEmbeddings.length; token += 1) {
        this.tokenEmbeddings[token] = randomWeight(0.15);
      }
      for (var pos = 0; pos < this.positionEmbeddings.length; pos += 1) {
        this.positionEmbeddings[pos] = randomWeight(0.08);
      }

      var attentionScale = Math.sqrt(1 / Math.max(1, dim));
      for (var attn = 0; attn < this.Wq.length; attn += 1) {
        this.Wq[attn] = randomWeight(attentionScale);
        this.Wk[attn] = randomWeight(attentionScale);
        this.Wv[attn] = randomWeight(attentionScale);
      }

      var ffScale = Math.sqrt(2 / Math.max(1, dim + ff));
      for (var ffIndex = 0; ffIndex < this.Wff1.length; ffIndex += 1) {
        this.Wff1[ffIndex] = randomWeight(ffScale);
      }

      var outScale = Math.sqrt(2 / Math.max(1, ff + vocabSize));
      for (var out = 0; out < this.Wout.length; out += 1) {
        this.Wout[out] = randomWeight(outScale);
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

    _project(input, weights) {
      var length = this.contextLength;
      var dim = this.embeddingSize;
      var output = zeros(length * dim);

      for (var position = 0; position < length; position += 1) {
        for (var outDim = 0; outDim < dim; outDim += 1) {
          var value = 0;
          for (var inDim = 0; inDim < dim; inDim += 1) {
            value += input[position * dim + inDim] * weights[inDim * dim + outDim];
          }
          output[position * dim + outDim] = value;
        }
      }

      return output;
    }

    forwardFromIndices(indices) {
      var length = this.contextLength;
      var dim = this.embeddingSize;
      var ff = this.feedForwardSize;
      var vocabSize = this.vocabulary.length;
      var sqrtDim = Math.sqrt(dim);
      var input = zeros(length * dim);

      for (var position = 0; position < length; position += 1) {
        var charIndex = indices[position] || 0;
        for (var d = 0; d < dim; d += 1) {
          input[position * dim + d] =
            this.tokenEmbeddings[charIndex * dim + d] +
            this.positionEmbeddings[position * dim + d];
        }
      }

      var queries = this._project(input, this.Wq);
      var keys = this._project(input, this.Wk);
      var values = this._project(input, this.Wv);
      var scores = zeros(length * length);
      var attention = zeros(length * length);
      var attended = zeros(length * dim);

      for (var queryPosition = 0; queryPosition < length; queryPosition += 1) {
        var rowScores = zeros(length);
        for (var keyPosition = 0; keyPosition < length; keyPosition += 1) {
          var score = 0;
          for (var scoreDim = 0; scoreDim < dim; scoreDim += 1) {
            score += queries[queryPosition * dim + scoreDim] * keys[keyPosition * dim + scoreDim];
          }
          score /= sqrtDim;
          scores[queryPosition * length + keyPosition] = score;
          rowScores[keyPosition] = score;
        }

        var rowAttention = softmax(rowScores);
        for (var attnCol = 0; attnCol < length; attnCol += 1) {
          attention[queryPosition * length + attnCol] = rowAttention[attnCol];
        }

        for (var valueDim = 0; valueDim < dim; valueDim += 1) {
          var mixedValue = 0;
          for (var valuePosition = 0; valuePosition < length; valuePosition += 1) {
            mixedValue += rowAttention[valuePosition] * values[valuePosition * dim + valueDim];
          }
          attended[queryPosition * dim + valueDim] = mixedValue;
        }
      }

      var lastPosition = length - 1;
      var residual = zeros(dim);
      for (var residualDim = 0; residualDim < dim; residualDim += 1) {
        residual[residualDim] =
          attended[lastPosition * dim + residualDim] +
          input[lastPosition * dim + residualDim];
      }

      var ffRaw = zeros(ff);
      var ffHidden = zeros(ff);
      for (var hiddenIndex = 0; hiddenIndex < ff; hiddenIndex += 1) {
        var hiddenValue = this.bff1[hiddenIndex];
        for (var ffIn = 0; ffIn < dim; ffIn += 1) {
          hiddenValue += residual[ffIn] * this.Wff1[ffIn * ff + hiddenIndex];
        }
        ffRaw[hiddenIndex] = hiddenValue;
        ffHidden[hiddenIndex] = Math.tanh(hiddenValue);
      }

      var logits = zeros(vocabSize);
      for (var vocabIndex = 0; vocabIndex < vocabSize; vocabIndex += 1) {
        var logit = this.bout[vocabIndex];
        for (var ffOut = 0; ffOut < ff; ffOut += 1) {
          logit += ffHidden[ffOut] * this.Wout[ffOut * vocabSize + vocabIndex];
        }
        logits[vocabIndex] = logit;
      }

      var probabilities = softmax(logits);
      var predictedIndex = probabilities.length ? argMax(probabilities) : 0;

      return {
        indices: indices,
        contextChars: indices.map(function (index) {
          return this.vocabulary[index] || "";
        }, this),
        input: input,
        queries: queries,
        keys: keys,
        values: values,
        scores: scores,
        attention: attention,
        attentionRows: attentionRows(attention, length),
        attended: attended,
        residual: residual,
        ffRaw: ffRaw,
        ffHidden: ffHidden,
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

      var lr = clampNumber(learningRate, 0.0005, 0.5, 0.03);
      var clip = 4;
      var length = this.contextLength;
      var dim = this.embeddingSize;
      var ff = this.feedForwardSize;
      var vocabSize = this.vocabulary.length;
      var targetIndex = this._indexForChar(example.target);
      var indices = this.contextToIndices(example.context);
      var forward = this.forwardFromIndices(indices);
      var probability = Math.max(forward.probabilities[targetIndex], 1e-12);
      var loss = -Math.log(probability);

      var dWout = zeros(this.Wout.length);
      var dbout = zeros(this.bout.length);
      var dWff1 = zeros(this.Wff1.length);
      var dbff1 = zeros(this.bff1.length);
      var dWq = zeros(this.Wq.length);
      var dWk = zeros(this.Wk.length);
      var dWv = zeros(this.Wv.length);
      var dTokenEmbeddings = zeros(this.tokenEmbeddings.length);
      var dPositionEmbeddings = zeros(this.positionEmbeddings.length);
      var dLogits = zeros(vocabSize);
      var dFfHidden = zeros(ff);
      var dFfRaw = zeros(ff);
      var dResidual = zeros(dim);
      var dInput = zeros(length * dim);
      var dAttended = zeros(length * dim);
      var dAttention = zeros(length * length);
      var dQueries = zeros(length * dim);
      var dKeys = zeros(length * dim);
      var dValues = zeros(length * dim);

      for (var vocabIndex = 0; vocabIndex < vocabSize; vocabIndex += 1) {
        dLogits[vocabIndex] = forward.probabilities[vocabIndex];
      }
      dLogits[targetIndex] -= 1;

      for (var hiddenIndex = 0; hiddenIndex < ff; hiddenIndex += 1) {
        for (var outIndex = 0; outIndex < vocabSize; outIndex += 1) {
          dWout[hiddenIndex * vocabSize + outIndex] += forward.ffHidden[hiddenIndex] * dLogits[outIndex];
          dFfHidden[hiddenIndex] += dLogits[outIndex] * this.Wout[hiddenIndex * vocabSize + outIndex];
        }
      }

      for (var outBias = 0; outBias < vocabSize; outBias += 1) {
        dbout[outBias] += dLogits[outBias];
      }

      for (var ffIndex = 0; ffIndex < ff; ffIndex += 1) {
        dFfRaw[ffIndex] = dFfHidden[ffIndex] * (1 - forward.ffHidden[ffIndex] * forward.ffHidden[ffIndex]);
        dbff1[ffIndex] += dFfRaw[ffIndex];
        for (var residualDim = 0; residualDim < dim; residualDim += 1) {
          dWff1[residualDim * ff + ffIndex] += forward.residual[residualDim] * dFfRaw[ffIndex];
          dResidual[residualDim] += dFfRaw[ffIndex] * this.Wff1[residualDim * ff + ffIndex];
        }
      }

      var lastPosition = length - 1;
      for (var residualIndex = 0; residualIndex < dim; residualIndex += 1) {
        dAttended[lastPosition * dim + residualIndex] += dResidual[residualIndex];
        dInput[lastPosition * dim + residualIndex] += dResidual[residualIndex];
      }

      for (var queryPosition = 0; queryPosition < length; queryPosition += 1) {
        for (var keyPosition = 0; keyPosition < length; keyPosition += 1) {
          var attentionGrad = 0;
          for (var valueDim = 0; valueDim < dim; valueDim += 1) {
            attentionGrad +=
              dAttended[queryPosition * dim + valueDim] *
              forward.values[keyPosition * dim + valueDim];
            dValues[keyPosition * dim + valueDim] +=
              forward.attention[queryPosition * length + keyPosition] *
              dAttended[queryPosition * dim + valueDim];
          }
          dAttention[queryPosition * length + keyPosition] += attentionGrad;
        }
      }

      var sqrtDim = Math.sqrt(dim);
      for (var softmaxRow = 0; softmaxRow < length; softmaxRow += 1) {
        var rowDot = 0;
        for (var softmaxCol = 0; softmaxCol < length; softmaxCol += 1) {
          rowDot +=
            dAttention[softmaxRow * length + softmaxCol] *
            forward.attention[softmaxRow * length + softmaxCol];
        }

        for (var scoreCol = 0; scoreCol < length; scoreCol += 1) {
          var dScore =
            forward.attention[softmaxRow * length + scoreCol] *
            (dAttention[softmaxRow * length + scoreCol] - rowDot);

          for (var scoreDim = 0; scoreDim < dim; scoreDim += 1) {
            dQueries[softmaxRow * dim + scoreDim] +=
              dScore * forward.keys[scoreCol * dim + scoreDim] / sqrtDim;
            dKeys[scoreCol * dim + scoreDim] +=
              dScore * forward.queries[softmaxRow * dim + scoreDim] / sqrtDim;
          }
        }
      }

      for (var position = 0; position < length; position += 1) {
        for (var inDim = 0; inDim < dim; inDim += 1) {
          for (var outDim = 0; outDim < dim; outDim += 1) {
            dWq[inDim * dim + outDim] +=
              forward.input[position * dim + inDim] *
              dQueries[position * dim + outDim];
            dWk[inDim * dim + outDim] +=
              forward.input[position * dim + inDim] *
              dKeys[position * dim + outDim];
            dWv[inDim * dim + outDim] +=
              forward.input[position * dim + inDim] *
              dValues[position * dim + outDim];

            dInput[position * dim + inDim] +=
              dQueries[position * dim + outDim] * this.Wq[inDim * dim + outDim] +
              dKeys[position * dim + outDim] * this.Wk[inDim * dim + outDim] +
              dValues[position * dim + outDim] * this.Wv[inDim * dim + outDim];
          }
        }
      }

      for (var inputPosition = 0; inputPosition < length; inputPosition += 1) {
        var charIndex = indices[inputPosition];
        for (var embeddingDim = 0; embeddingDim < dim; embeddingDim += 1) {
          dTokenEmbeddings[charIndex * dim + embeddingDim] += dInput[inputPosition * dim + embeddingDim];
          dPositionEmbeddings[inputPosition * dim + embeddingDim] += dInput[inputPosition * dim + embeddingDim];
        }
      }

      var changeTotal = 0;
      var changeCount = 0;

      function applyGrad(array, gradArray) {
        for (var gradIndex = 0; gradIndex < array.length; gradIndex += 1) {
          var grad = Math.max(-clip, Math.min(clip, gradArray[gradIndex]));
          var delta = lr * grad;
          array[gradIndex] -= delta;
          changeTotal += Math.abs(delta);
          changeCount += 1;
        }
      }

      applyGrad(this.Wout, dWout);
      applyGrad(this.bout, dbout);
      applyGrad(this.Wff1, dWff1);
      applyGrad(this.bff1, dbff1);
      applyGrad(this.Wq, dWq);
      applyGrad(this.Wk, dWk);
      applyGrad(this.Wv, dWv);
      applyGrad(this.tokenEmbeddings, dTokenEmbeddings);
      applyGrad(this.positionEmbeddings, dPositionEmbeddings);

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
        attentionRows: forward.attentionRows,
        queries: forward.queries,
        keys: forward.keys,
        values: forward.values,
        ffHidden: forward.ffHidden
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
      var size = Math.round(clampNumber(batchSize, 1, 96, 12));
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

      this._recordEvaluationLoss(96);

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
      var size = Math.round(clampNumber(batchSize, 1, 96, 12));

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
      this._recordEvaluationLoss(96);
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

      var count = Math.min(this.examples.length, Math.round(clampNumber(sampleCount, 1, 300, 48)));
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
      var sum = Array.from(probs).reduce(function (total, value) {
        return total + value;
      }, 0);

      return {
        requestedContext: String(context || ""),
        usedContext: forward.contextChars.join(""),
        backedOff: false,
        probabilities: probabilityEntries(this.vocabulary, probs),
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
      var requestedLength = Math.round(clampNumber(length, 0, 2500, 120));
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
        attentionRows: forward.attentionRows,
        queries: forward.queries,
        keys: forward.keys,
        values: forward.values,
        ffHidden: forward.ffHidden,
        loss: this.currentLoss
      };
    }

    getAttentionRowSums(context) {
      if (!this.vocabulary.length) {
        return [];
      }

      var forward = this.forward(context || "");
      var sums = [];
      for (var row = 0; row < this.contextLength; row += 1) {
        sums.push(rowSum(forward.attention, row, this.contextLength));
      }
      return sums;
    }

    getStats() {
      return {
        characters: this.text.length,
        vocabularySize: this.vocabulary.length,
        examples: this.examples.length,
        contextLength: this.contextLength,
        embeddingSize: this.embeddingSize,
        feedForwardSize: this.feedForwardSize,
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
    var tiny = new TinyTransformerTextModel({
      contextLength: 4,
      embeddingSize: 6,
      feedForwardSize: 12
    });
    tiny.resetForTraining("abababababababababababab", {
      contextLength: 4,
      embeddingSize: 6,
      feedForwardSize: 12
    });
    var before = tiny.evaluateLoss(16);
    for (var epoch = 0; epoch < 8; epoch += 1) {
      tiny.trainEpoch(0.035, 8);
    }
    var after = tiny.evaluateLoss(16);
    return {
      before: before,
      after: after,
      ok: Number.isFinite(before) && Number.isFinite(after) && after < before
    };
  }

  global.TextGoblinTransformer = {
    TinyTransformerTextModel: TinyTransformerTextModel,
    runTinyReductionCheck: runTinyReductionCheck
  };
})(typeof window !== "undefined" ? window : globalThis);
