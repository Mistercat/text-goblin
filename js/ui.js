(function (global) {
  "use strict";

  var charts = global.TextGoblinCharts;
  var animationId = 0;

  function clear(element) {
    while (element.firstChild) {
      element.removeChild(element.firstChild);
    }
  }

  function formatNumber(value) {
    return new Intl.NumberFormat().format(value);
  }

  function formatContext(context) {
    if (context === "") {
      return "(empty)";
    }
    return context
      .replaceAll(" ", "space")
      .replaceAll("\n", "\\n")
      .replaceAll("\r", "\\r")
      .replaceAll("\t", "\\t");
  }

  function renderStats(container, stats) {
    clear(container);

    [
      ["Characters", stats.characters],
      ["Unique characters", stats.uniqueCharacters],
      ["Unique contexts", stats.uniqueContexts],
      ["Order", stats.order]
    ].forEach(function (item) {
      var stat = document.createElement("div");
      stat.className = "stat";

      var value = document.createElement("span");
      value.className = "value";
      value.textContent = formatNumber(item[1]);

      var label = document.createElement("span");
      label.className = "label";
      label.textContent = item[0];

      stat.appendChild(value);
      stat.appendChild(label);
      container.appendChild(stat);
    });
  }

  function renderSeedContext(container, seed, order) {
    clear(container);

    var value = String(seed || "");
    if (value.length === 0) {
      container.textContent = "Seed is empty. Generation will start from the corpus-wide character distribution.";
      return;
    }

    var prefix = value.slice(0, Math.max(0, value.length - order));
    var context = value.slice(-order);

    if (prefix) {
      var prefixSpan = document.createElement("span");
      prefixSpan.textContent = prefix;
      container.appendChild(prefixSpan);
    }

    var contextSpan = document.createElement("span");
    contextSpan.className = "context-mark";
    contextSpan.textContent = context;
    container.appendChild(contextSpan);
  }

  function renderPredictions(list, probabilityInfo, limit) {
    clear(list);

    var probabilities = probabilityInfo && probabilityInfo.probabilities
      ? probabilityInfo.probabilities.slice(0, limit || 8)
      : [];

    if (probabilities.length === 0) {
      var empty = document.createElement("li");
      empty.className = "empty-note";
      empty.textContent = "No predictions yet.";
      list.appendChild(empty);
      return;
    }

    probabilities.forEach(function (item) {
      var li = document.createElement("li");

      var label = document.createElement("strong");
      label.textContent = charts.formatChar(item.char);

      var meta = document.createElement("span");
      meta.className = "prediction-meta";
      if (Number.isFinite(item.count)) {
        meta.textContent = "  " + charts.percent(item.probability) + " from " + item.count + " count" + (item.count === 1 ? "" : "s");
      } else {
        meta.textContent = "  " + charts.percent(item.probability);
      }

      li.appendChild(label);
      li.appendChild(meta);
      list.appendChild(li);
    });
  }

  function renderChecks(list, checks) {
    clear(list);

    if (!checks.length) {
      var empty = document.createElement("li");
      empty.className = "check-warn";
      empty.textContent = "No checks have run yet.";
      list.appendChild(empty);
      return;
    }

    checks.forEach(function (check) {
      var item = document.createElement("li");
      item.className = "check-" + check.status;

      var dot = document.createElement("span");
      dot.className = "check-dot";

      var copy = document.createElement("span");
      var title = document.createElement("span");
      title.className = "check-title";
      title.textContent = check.title;

      var detail = document.createElement("span");
      detail.className = "check-detail";
      detail.textContent = check.detail;

      copy.appendChild(title);
      copy.appendChild(detail);
      item.appendChild(dot);
      item.appendChild(copy);
      list.appendChild(item);
    });
  }

  function appendSeedWithContext(pre, seed, order) {
    var value = String(seed || "");
    var seedSpan = document.createElement("span");
    seedSpan.className = "seed-part";

    if (value.length > 0) {
      var prefix = value.slice(0, Math.max(0, value.length - order));
      var context = value.slice(-order);
      if (prefix) {
        seedSpan.appendChild(document.createTextNode(prefix));
      }
      var contextSpan = document.createElement("span");
      contextSpan.className = "context-mark";
      contextSpan.textContent = context;
      seedSpan.appendChild(contextSpan);
    }

    pre.appendChild(seedSpan);
  }

  function renderGeneratedText(pre, seed, generated, order, animate) {
    animationId += 1;
    var currentAnimation = animationId;
    clear(pre);

    appendSeedWithContext(pre, seed, order);

    var generatedSpan = document.createElement("span");
    generatedSpan.className = "generated-part";
    pre.appendChild(generatedSpan);

    if (!animate || generated.length > 900) {
      generatedSpan.textContent = generated;
      return;
    }

    var index = 0;
    function draw() {
      if (currentAnimation !== animationId) {
        return;
      }

      var chunk = generated.length > 220 ? 5 : 2;
      index = Math.min(generated.length, index + chunk);
      generatedSpan.textContent = generated.slice(0, index);
      pre.scrollTop = pre.scrollHeight;

      if (index < generated.length) {
        window.requestAnimationFrame(draw);
      }
    }

    window.requestAnimationFrame(draw);
  }

  function renderTemperatureComparisons(container, comparisons, order) {
    clear(container);

    if (!comparisons.length) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "Generate text to compare temperatures.";
      container.appendChild(empty);
      return;
    }

    comparisons.forEach(function (comparison) {
      var item = document.createElement("article");
      item.className = "comparison-item";

      var title = document.createElement("h3");
      title.textContent = "Temperature " + comparison.temperature.toFixed(1);

      var pre = document.createElement("pre");
      appendSeedWithContext(pre, comparison.seed, order);
      var generatedSpan = document.createElement("span");
      generatedSpan.textContent = comparison.generated;
      pre.appendChild(generatedSpan);

      item.appendChild(title);
      item.appendChild(pre);
      container.appendChild(item);
    });
  }

  function setStatus(element, message) {
    element.textContent = message || "";
  }

  function renderGenericStats(container, items) {
    clear(container);

    items.forEach(function (item) {
      var stat = document.createElement("div");
      stat.className = "stat";

      var value = document.createElement("span");
      value.className = "value";
      value.textContent = item.value;

      var label = document.createElement("span");
      label.className = "label";
      label.textContent = item.label;

      stat.appendChild(value);
      stat.appendChild(label);
      container.appendChild(stat);
    });
  }

  function renderTokenStrip(container, chars) {
    clear(container);

    if (!chars || !chars.length) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "No context yet.";
      container.appendChild(empty);
      return;
    }

    chars.forEach(function (char) {
      var token = document.createElement("span");
      token.className = "token-mini";
      token.textContent = charts.formatChar(char);
      token.title = JSON.stringify(char);
      container.appendChild(token);
    });
  }

  function renderVectorHeatmap(container, values, options) {
    var settings = options || {};
    var maxItems = settings.maxItems || 48;
    var label = settings.label || "";
    clear(container);

    if (!values || !values.length) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "No values yet.";
      container.appendChild(empty);
      return;
    }

    var shown = Array.from(values).slice(0, maxItems);
    var maxAbs = shown.reduce(function (max, value) {
      return Math.max(max, Math.abs(value));
    }, 0) || 1;

    shown.forEach(function (value, index) {
      var cell = document.createElement("span");
      var strength = Math.min(1, Math.abs(value) / maxAbs);
      var color = value >= 0
        ? "rgba(31, 122, 118, " + (0.16 + strength * 0.74).toFixed(3) + ")"
        : "rgba(169, 63, 85, " + (0.16 + strength * 0.74).toFixed(3) + ")";
      cell.className = "heat-cell";
      cell.style.background = color;
      cell.title = label + " " + index + ": " + value.toFixed(4);
      container.appendChild(cell);
    });
  }

  function renderLossChart(container, history) {
    clear(container);

    if (!history || history.length < 2) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "Loss history appears after training steps.";
      container.appendChild(empty);
      return;
    }

    var max = Math.max.apply(null, history);
    var min = Math.min.apply(null, history);
    var span = Math.max(0.000001, max - min);

    history.forEach(function (loss) {
      var bar = document.createElement("span");
      var normalized = (loss - min) / span;
      bar.className = "loss-bar";
      bar.style.height = (20 + normalized * 92).toFixed(2) + "px";
      bar.title = loss.toFixed(4);
      container.appendChild(bar);
    });
  }

  function renderAttentionPositionOptions(select, chars, selectedIndex) {
    clear(select);

    if (!chars || !chars.length) {
      var empty = document.createElement("option");
      empty.value = "0";
      empty.textContent = "No tokens";
      select.appendChild(empty);
      return;
    }

    chars.forEach(function (char, index) {
      var option = document.createElement("option");
      option.value = String(index);
      option.textContent = (index + 1) + ": " + charts.formatChar(char);
      select.appendChild(option);
    });

    select.value = String(Math.min(chars.length - 1, Math.max(0, selectedIndex || 0)));
  }

  function renderAttentionHeatmap(container, chars, rows, selectedIndex) {
    clear(container);

    if (!chars || !chars.length || !rows || !rows.length) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "No attention values yet.";
      container.appendChild(empty);
      return;
    }

    var grid = document.createElement("div");
    grid.className = "attention-grid";
    grid.style.gridTemplateColumns = "48px repeat(" + chars.length + ", minmax(30px, 1fr))";

    var corner = document.createElement("span");
    corner.className = "attention-label corner";
    corner.textContent = "Q/K";
    grid.appendChild(corner);

    chars.forEach(function (char, index) {
      var label = document.createElement("span");
      label.className = "attention-label";
      label.textContent = charts.formatChar(char);
      label.title = "Key " + (index + 1) + ": " + JSON.stringify(char);
      grid.appendChild(label);
    });

    rows.forEach(function (row, rowIndex) {
      var rowLabel = document.createElement("span");
      rowLabel.className = "attention-label row-label" + (rowIndex === selectedIndex ? " selected" : "");
      rowLabel.textContent = charts.formatChar(chars[rowIndex]);
      rowLabel.title = "Query " + (rowIndex + 1) + ": " + JSON.stringify(chars[rowIndex]);
      grid.appendChild(rowLabel);

      row.forEach(function (value, colIndex) {
        var cell = document.createElement("span");
        var strength = Math.min(1, Math.max(0, value));
        cell.className = "attention-cell" + (rowIndex === selectedIndex ? " selected-row" : "");
        cell.style.background = "rgba(31, 122, 118, " + (0.08 + strength * 0.84).toFixed(3) + ")";
        cell.title =
          "Query " + (rowIndex + 1) +
          " attends to key " + (colIndex + 1) +
          ": " + charts.percent(value);
        grid.appendChild(cell);
      });
    });

    container.appendChild(grid);
  }

  function renderAttentionDistribution(container, chars, row) {
    clear(container);

    if (!chars || !chars.length || !row || !row.length) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "Select a token to inspect its attention.";
      container.appendChild(empty);
      return;
    }

    row.forEach(function (value, index) {
      var item = document.createElement("div");
      item.className = "probability-row";

      var label = document.createElement("span");
      label.className = "char-pill";
      label.textContent = (index + 1) + ":" + charts.formatChar(chars[index]);
      label.title = JSON.stringify(chars[index]);

      var track = document.createElement("div");
      track.className = "bar-track";

      var fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = Math.max(1, value * 100) + "%";
      track.appendChild(fill);

      var percent = document.createElement("span");
      percent.className = "probability-value";
      percent.textContent = charts.percent(value);

      item.appendChild(label);
      item.appendChild(track);
      item.appendChild(percent);
      container.appendChild(item);
    });
  }

  function renderCheckpointSamples(container, samples) {
    clear(container);

    if (!samples || !samples.length) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "Train normally to collect milestone snapshots, or build all checkpoints at once.";
      container.appendChild(empty);
      return;
    }

    samples.forEach(function (sample) {
      var item = document.createElement("article");
      item.className = "checkpoint-item";

      var title = document.createElement("h3");
      title.textContent = sample.epoch + " epoch" + (sample.epoch === 1 ? "" : "s");

      var meta = document.createElement("p");
      meta.className = "checkpoint-meta";
      meta.textContent = "Eval loss " + (Number.isFinite(sample.loss) ? sample.loss.toFixed(4) : "-");

      var pre = document.createElement("pre");
      pre.textContent = sample.text || "";

      item.appendChild(title);
      item.appendChild(meta);
      item.appendChild(pre);
      container.appendChild(item);
    });
  }

  function renderWhatChanged(container, items) {
    clear(container);

    if (!items || !items.length) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "Train the model to see what changed.";
      container.appendChild(empty);
      return;
    }

    var list = document.createElement("ul");
    items.forEach(function (item) {
      var li = document.createElement("li");
      var title = document.createElement("strong");
      title.textContent = item.title;
      var detail = document.createElement("span");
      detail.textContent = item.detail;
      li.appendChild(title);
      li.appendChild(detail);
      list.appendChild(li);
    });
    container.appendChild(list);
  }

  global.TextGoblinUI = {
    clear: clear,
    formatNumber: formatNumber,
    formatContext: formatContext,
    renderStats: renderStats,
    renderSeedContext: renderSeedContext,
    renderPredictions: renderPredictions,
    renderChecks: renderChecks,
    renderGeneratedText: renderGeneratedText,
    renderTemperatureComparisons: renderTemperatureComparisons,
    renderGenericStats: renderGenericStats,
    renderTokenStrip: renderTokenStrip,
    renderVectorHeatmap: renderVectorHeatmap,
    renderLossChart: renderLossChart,
    renderAttentionPositionOptions: renderAttentionPositionOptions,
    renderAttentionHeatmap: renderAttentionHeatmap,
    renderAttentionDistribution: renderAttentionDistribution,
    renderCheckpointSamples: renderCheckpointSamples,
    renderWhatChanged: renderWhatChanged,
    setStatus: setStatus
  };
})(window);
