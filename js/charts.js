(function (global) {
  "use strict";

  function formatChar(char) {
    if (char === " ") {
      return "space";
    }
    if (char === "\n") {
      return "\\n";
    }
    if (char === "\r") {
      return "\\r";
    }
    if (char === "\t") {
      return "\\t";
    }
    if (char === "") {
      return "empty";
    }
    return char;
  }

  function percent(value) {
    return (value * 100).toFixed(value >= 0.1 ? 1 : 2) + "%";
  }

  function clear(element) {
    while (element.firstChild) {
      element.removeChild(element.firstChild);
    }
  }

  function renderProbabilityChart(container, probabilityInfo, limit) {
    clear(container);

    var probabilities = probabilityInfo && probabilityInfo.probabilities
      ? probabilityInfo.probabilities.slice(0, limit || 12)
      : [];

    if (probabilities.length === 0) {
      var empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent = "Train on more text to see next-character probabilities.";
      container.appendChild(empty);
      return;
    }

    probabilities.forEach(function (item) {
      var row = document.createElement("div");
      row.className = "probability-row";

      var char = document.createElement("span");
      char.className = "char-pill";
      char.title = JSON.stringify(item.char);
      char.textContent = formatChar(item.char);

      var track = document.createElement("div");
      track.className = "bar-track";

      var fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = Math.max(1, item.probability * 100) + "%";
      track.appendChild(fill);

      var value = document.createElement("span");
      value.className = "probability-value";
      value.textContent = percent(item.probability);

      row.appendChild(char);
      row.appendChild(track);
      row.appendChild(value);
      container.appendChild(row);
    });
  }

  global.TextGoblinCharts = {
    renderProbabilityChart: renderProbabilityChart,
    formatChar: formatChar,
    percent: percent
  };
})(window);
