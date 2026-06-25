(function (global) {
  "use strict";

  function clampNumber(value, min, max, fallback) {
    var parsed = Number(value);
    if (!Number.isFinite(parsed)) {
      return fallback;
    }
    return Math.min(max, Math.max(min, parsed));
  }

  function sortedEntriesFromCounts(counts) {
    var total = 0;
    counts.forEach(function (count) {
      total += count;
    });

    if (total <= 0) {
      return [];
    }

    return Array.from(counts.entries())
      .map(function (entry) {
        return {
          char: entry[0],
          count: entry[1],
          probability: entry[1] / total
        };
      })
      .sort(function (a, b) {
        if (b.probability !== a.probability) {
          return b.probability - a.probability;
        }
        return a.char.localeCompare(b.char);
      });
  }

  function distributionEntropy(probabilities) {
    return probabilities.reduce(function (sum, item) {
      if (item.probability <= 0) {
        return sum;
      }
      return sum - item.probability * Math.log2(item.probability);
    }, 0);
  }

  class NGramModel {
    constructor(order) {
      this.setOrder(order || 2);
      this.reset();
    }

    setOrder(order) {
      this.order = Math.round(clampNumber(order, 1, 5, 2));
    }

    reset() {
      this.trainingText = "";
      this.contexts = new Map();
      this.globalCounts = new Map();
      this.uniqueCharacters = new Set();
      this.totalCharacters = 0;
    }

    train(text, order) {
      if (order !== undefined) {
        this.setOrder(order);
      }

      this.reset();
      this.trainingText = String(text || "");
      this.totalCharacters = this.trainingText.length;

      for (var index = 0; index < this.trainingText.length; index += 1) {
        var nextChar = this.trainingText[index];
        this.uniqueCharacters.add(nextChar);
        this._addToCounts(this.globalCounts, nextChar);

        var maxLength = Math.min(this.order, index);
        for (var length = 0; length <= maxLength; length += 1) {
          var context = this.trainingText.slice(index - length, index);
          this._addContextCount(context, nextChar);
        }
      }

      return this;
    }

    _addToCounts(counts, char) {
      counts.set(char, (counts.get(char) || 0) + 1);
    }

    _addContextCount(context, char) {
      if (!this.contexts.has(context)) {
        this.contexts.set(context, new Map());
      }
      this._addToCounts(this.contexts.get(context), char);
    }

    normalizeContext(context) {
      var value = String(context || "");
      if (value.length <= this.order) {
        return value;
      }
      return value.slice(-this.order);
    }

    getStats() {
      var exactContexts = 0;
      this.contexts.forEach(function (_counts, context) {
        if (context.length === this.order) {
          exactContexts += 1;
        }
      }, this);

      return {
        order: this.order,
        characters: this.totalCharacters,
        uniqueCharacters: this.uniqueCharacters.size,
        uniqueContexts: exactContexts,
        allBackoffContexts: this.contexts.size
      };
    }

    getKnownContexts(limit) {
      var max = Math.round(clampNumber(limit, 1, 500, 120));
      return Array.from(this.contexts.entries())
        .filter(function (entry) {
          return entry[0].length === this.order;
        }, this)
        .map(function (entry) {
          var total = 0;
          entry[1].forEach(function (count) {
            total += count;
          });
          return {
            context: entry[0],
            count: total
          };
        })
        .sort(function (a, b) {
          if (b.count !== a.count) {
            return b.count - a.count;
          }
          return a.context.localeCompare(b.context);
        })
        .slice(0, max);
    }

    getContextCounts(context, allowBackoff) {
      var requested = this.normalizeContext(context);
      var candidate = requested;
      var canBackoff = allowBackoff !== false;

      while (candidate.length >= 0) {
        if (this.contexts.has(candidate)) {
          return {
            requestedContext: requested,
            usedContext: candidate,
            backedOff: candidate !== requested,
            counts: this.contexts.get(candidate)
          };
        }

        if (!canBackoff || candidate.length === 0) {
          break;
        }

        candidate = candidate.slice(1);
      }

      if (this.globalCounts.size > 0) {
        return {
          requestedContext: requested,
          usedContext: "",
          backedOff: requested !== "",
          counts: this.globalCounts
        };
      }

      return {
        requestedContext: requested,
        usedContext: "",
        backedOff: requested !== "",
        counts: new Map()
      };
    }

    getProbabilities(context, options) {
      var settings = options || {};
      var info = this.getContextCounts(context, settings.allowBackoff);
      var probabilities = sortedEntriesFromCounts(info.counts);
      var sum = probabilities.reduce(function (total, item) {
        return total + item.probability;
      }, 0);

      return {
        requestedContext: info.requestedContext,
        usedContext: info.usedContext,
        backedOff: info.backedOff,
        probabilities: probabilities,
        probabilitySum: sum,
        totalCount: probabilities.reduce(function (total, item) {
          return total + item.count;
        }, 0)
      };
    }

    getAdjustedDistribution(context, temperature, topK) {
      var base = this.getProbabilities(context);
      var limited = base.probabilities.slice();
      var k = Math.round(clampNumber(topK, 0, 1000, 0));
      var temp = clampNumber(temperature, 0.05, 5, 1);

      if (k > 0) {
        limited = limited.slice(0, k);
      }

      if (limited.length === 0) {
        return Object.assign({}, base, {
          temperature: temp,
          topK: k,
          probabilities: [],
          entropy: 0
        });
      }

      if (temp <= 0.051) {
        var first = limited[0];
        return Object.assign({}, base, {
          temperature: temp,
          topK: k,
          probabilities: limited.map(function (item, index) {
            return Object.assign({}, item, {
              probability: index === 0 ? 1 : 0
            });
          }),
          entropy: 0,
          selected: first.char
        });
      }

      var weighted = limited.map(function (item) {
        return Object.assign({}, item, {
          weight: Math.pow(item.probability, 1 / temp)
        });
      });
      var weightTotal = weighted.reduce(function (total, item) {
        return total + item.weight;
      }, 0);

      var adjusted = weighted.map(function (item) {
        return {
          char: item.char,
          count: item.count,
          probability: weightTotal > 0 ? item.weight / weightTotal : 0
        };
      });

      return Object.assign({}, base, {
        temperature: temp,
        topK: k,
        probabilities: adjusted,
        entropy: distributionEntropy(adjusted)
      });
    }

    sampleNext(context, temperature, topK, randomSource) {
      var random = typeof randomSource === "function" ? randomSource : Math.random;
      var adjusted = this.getAdjustedDistribution(context, temperature, topK);
      var probabilities = adjusted.probabilities;

      if (probabilities.length === 0) {
        return Object.assign({}, adjusted, {
          char: ""
        });
      }

      var target = random();
      var cumulative = 0;
      for (var index = 0; index < probabilities.length; index += 1) {
        cumulative += probabilities[index].probability;
        if (target <= cumulative || index === probabilities.length - 1) {
          return Object.assign({}, adjusted, {
            char: probabilities[index].char
          });
        }
      }

      return Object.assign({}, adjusted, {
        char: probabilities[probabilities.length - 1].char
      });
    }

    generate(seed, length, options) {
      var settings = options || {};
      var requestedLength = Math.round(clampNumber(length, 0, 5000, 100));
      var runningText = String(seed || "");
      var generated = "";
      var steps = [];

      for (var index = 0; index < requestedLength; index += 1) {
        var context = runningText.slice(-this.order);
        var sample = this.sampleNext(
          context,
          settings.temperature,
          settings.topK,
          settings.randomSource
        );

        if (!sample.char) {
          break;
        }

        generated += sample.char;
        runningText += sample.char;
        steps.push({
          context: context,
          usedContext: sample.usedContext,
          char: sample.char,
          backedOff: sample.backedOff
        });
      }

      return {
        seed: String(seed || ""),
        generated: generated,
        text: String(seed || "") + generated,
        requestedLength: requestedLength,
        steps: steps
      };
    }

    checkProbabilitySum(context) {
      var info = this.getProbabilities(context);
      return {
        context: info.usedContext,
        sum: info.probabilitySum,
        ok: info.probabilities.length > 0 && Math.abs(info.probabilitySum - 1) < 0.000001
      };
    }
  }

  global.TextGoblinNGram = {
    NGramModel: NGramModel,
    entropy: distributionEntropy
  };
})(typeof window !== "undefined" ? window : globalThis);
