(function () {
  "use strict";

  var palette = ["#d6532f", "#187c74", "#c5973e", "#3d6b9a", "#7c8f4f", "#ad5d78", "#677a80", "#9a6b3f", "#4d6fb3", "#b45f3c"];
  var levelText = { high: "高分区", medium: "较高分区", low: "常规分区", unavailable: "不可用" };
  var jaccardColor = "#3d6b9a";
  var state = { info: null, charts: {}, clusterData: null, clusterLoading: false, lastCompare: null };
  var numberFormat = new Intl.NumberFormat("zh-CN");

  function byId(id) { return document.getElementById(id); }
  function escapeHtml(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (char) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char];
    });
  }
  function fixed(value, digits) { return value == null ? "—" : Number(value).toFixed(digits == null ? 3 : digits); }

  async function api(url, options) {
    var response;
    try { response = await fetch(url, options); }
    catch (error) { throw new Error("无法连接 Flask 服务，请确认后端已经启动。"); }
    var data;
    try { data = await response.json(); }
    catch (error) { throw new Error("服务返回了无法解析的结果。"); }
    if (!response.ok) {
      var message = data && data.error && data.error.message ? data.error.message : "请求失败，请稍后重试。";
      throw new Error(message + (data && data.request_id ? "（请求 " + data.request_id + "）" : ""));
    }
    return data;
  }

  function chartFor(id) {
    if (!state.charts[id]) {
      if (!window.echarts) { throw new Error("ECharts 资源未加载。"); }
      state.charts[id] = window.echarts.init(byId(id), null, { renderer: "canvas" });
    }
    return state.charts[id];
  }

  function setBadge(element, key) {
    element.textContent = levelText[key] || key;
    element.className = "level-badge " + key;
  }

  function tokenMarkup(tokens, removed, includeRemoved) {
    var html = "";
    (tokens || []).forEach(function (token) { html += '<span title="保留的有效词">' + escapeHtml(token) + "</span>"; });
    if (includeRemoved) {
      (removed || []).forEach(function (token) { html += '<span class="removed" title="已去除的停用词">' + escapeHtml(token) + "</span>"; });
    }
    if (!html) { html = '<span class="empty-token">没有保留的有效词</span>'; }
    return html;
  }

  async function refreshStatus() {
    try {
      var health = await api("/api/health");
      byId("healthDot").className = "status-dot ok";
      byId("healthText").textContent = "模型就绪 · 在线推理";
      var info = await api("/api/model-info");
      state.info = info;
      byId("statTitles").textContent = numberFormat.format(info.title_count);
      byId("statPairs").textContent = numberFormat.format(info.pair_count);
      byId("statClusters").textContent = info.k;
      byId("clusterK").textContent = info.k;
      byId("silhouetteValue").textContent = fixed(info.silhouette, 4);
    } catch (error) {
      byId("healthDot").className = "status-dot bad";
      byId("healthText").textContent = "模型连接失败";
      console.error(error);
    }
  }

  function switchTab(name) {
    document.querySelectorAll(".mode-tab").forEach(function (tab) {
      var active = tab.dataset.tab === name;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
    });
    ["compare", "search", "cluster"].forEach(function (key) { byId("panel-" + key).hidden = key !== name; });
    if (name === "cluster") { loadClusters(); }
    window.setTimeout(function () {
      Object.keys(state.charts).forEach(function (key) { state.charts[key].resize(); });
      if (name === "compare" && state.lastCompare) { renderCompareChart(state.lastCompare); }
    }, 40);
  }

  function bindNavigation() {
    document.querySelectorAll(".mode-tab").forEach(function (tab) {
      tab.addEventListener("click", function () { switchTab(tab.dataset.tab); });
    });
    window.addEventListener("resize", function () {
      Object.keys(state.charts).forEach(function (key) { state.charts[key].resize(); });
      if (state.lastCompare && !byId("panel-compare").hidden) { renderCompareChart(state.lastCompare); }
    });
  }

  function gaugeSeries(center, value, color, name, unavailable, compact) {
    return {
      type: "gauge", center: center, radius: compact ? "39%" : "82%", startAngle: 210, endAngle: -30, min: 0, max: 1, splitNumber: 4,
      progress: { show: !unavailable, width: compact ? 9 : 13, roundCap: true, itemStyle: { color: color } },
      axisLine: { roundCap: true, lineStyle: { width: compact ? 9 : 13, color: [[1, "#e4dece"]] } },
      pointer: { show: false }, axisTick: { show: false }, splitLine: { show: false }, axisLabel: { show: false },
      anchor: { show: false }, title: { show: true, offsetCenter: [0, compact ? "78%" : "72%"], color: "#53615d", fontSize: compact ? 11 : 12, fontFamily: "Microsoft YaHei" },
      detail: { valueAnimation: true, offsetCenter: [0, "25%"], color: color, fontSize: compact ? 22 : 31, fontWeight: 600, fontFamily: "Consolas", formatter: function (number) { return unavailable ? "—" : Number(number).toFixed(3); } },
      data: [{ value: unavailable ? 0 : value, name: name }]
    };
  }

  function renderCompareChart(data) {
    var chart = chartFor("compareChart");
    var compact = byId("compareChart").clientWidth < 520;
    chart.setOption({
      animationDuration: 650,
      tooltip: { show: false },
      series: [
        gaugeSeries(["17%", "47%"], data.cosine_similarity, "#d6532f", "余弦", !data.cosine_available, compact),
        gaugeSeries(["50%", "47%"], data.edit_similarity, "#187c74", "编辑相似度", false, compact),
        gaugeSeries(["83%", "47%"], data.jaccard_similarity, jaccardColor, "Jaccard", false, compact)
      ]
    }, true);
  }

  function renderCompare(data) {
    state.lastCompare = data;
    byId("compareEmpty").hidden = true;
    byId("compareResult").hidden = false;
    var cosine = data.cosine_similarity;
    setBadge(byId("cosineLevel"), data.levels.cosine);
    setBadge(byId("editLevel"), data.levels.edit);
    byId("cosineExplain").textContent = data.cosine_available
      ? (cosine === 0 ? "两条标题没有共享当前词表中的有效词，TF-IDF 向量内积为 0。" : "余弦分数为 " + cosine.toFixed(4) + "。它由两条标题保留词的 TF-IDF 权重共同决定，分数越高表示在词项空间中的方向越接近。")
      : "至少一条标题没有命中当前词表，向量长度为零，无法定义余弦分数。";
    byId("editExplain").textContent = "把一条标题变成另一条，需要插入、删除或替换字符的最少次数是 " + data.edit_distance + "。这个分数同时考虑字词顺序与局部改写。";
    byId("jaccardExplain").textContent = "Jaccard 分数为 " + fixed(data.jaccard_similarity, 4) + "。先去掉标点和空白，再比较两条标题中相邻字符组成的片段。";
    var lengthA = Array.from(data.title_a.normalized_text).length;
    var lengthB = Array.from(data.title_b.normalized_text).length;
    byId("editFormula").textContent = "1 − " + data.edit_distance + " ÷ max(" + lengthA + ", " + lengthB + ") = " + data.edit_similarity.toFixed(4);
    byId("tokensA").innerHTML = tokenMarkup(data.title_a.tokens, data.title_a.removed_stopwords, false);
    byId("tokensB").innerHTML = tokenMarkup(data.title_b.tokens, data.title_b.removed_stopwords, false);
    var warning = byId("compareWarning");
    warning.hidden = !data.cosine_warning;
    warning.textContent = data.cosine_warning || "";
    byId("compareResult").dataset.requestId = data.request_id;
    byId("compareResult").querySelector(".cosine-note .metric-explain").title = "有效词覆盖率：A " + Math.round(data.title_a.vocabulary_coverage * 100) + "%，B " + Math.round(data.title_b.vocabulary_coverage * 100) + "%";
    renderCompareChart(data);
  }

  function bindCompare() {
    byId("compareExample").addEventListener("click", function () {
      byId("titleA").value = "音乐结构对紧张感加工的影响";
      byId("titleB").value = "调性结构对音乐紧张感的影响";
      byId("compareError").textContent = "";
      switchTab("compare");
      byId("compareForm").requestSubmit();
    });
    byId("compareForm").addEventListener("submit", async function (event) {
      event.preventDefault();
      var a = byId("titleA").value.trim();
      var b = byId("titleB").value.trim();
      byId("compareError").textContent = "";
      if (!a || !b) { byId("compareError").textContent = "请同时填写两条标题后再计算。"; return; }
      var button = byId("compareSubmit");
      button.disabled = true; button.querySelector("span").textContent = "正在计算";
      try {
        var data = await api("/api/compare", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title_a: a, title_b: b }) });
        renderCompare(data);
      } catch (error) { byId("compareError").textContent = error.message; }
      finally { button.disabled = false; button.querySelector("span").textContent = "计算相似度"; }
    });
  }

  function renderSearchChart(data) {
    var chart = chartFor("searchChart");
    var results = data.results;
    var container = byId("searchChart");
    container.style.height = Math.max(310, results.length * 30 + 105) + "px";
    chart.resize();
    var categories = results.map(function (row) { return row.title.length > 22 ? row.title.slice(0, 21) + "…" : row.title; }).reverse();
    var series = [];
    if (data.cosine_available) {
      series.push({ name: "余弦相似度", type: "bar", barMaxWidth: 9, itemStyle: { color: "#d6532f", borderRadius: [0, 3, 3, 0] }, data: results.map(function (row) { return row.cosine_similarity; }).reverse() });
    }
    series.push({ name: "编辑距离相似度", type: "bar", barMaxWidth: 9, itemStyle: { color: "#187c74", borderRadius: [0, 3, 3, 0] }, data: results.map(function (row) { return row.edit_similarity; }).reverse() });
    series.push({ name: "Jaccard", type: "bar", barMaxWidth: 9, itemStyle: { color: jaccardColor, borderRadius: [0, 3, 3, 0] }, data: results.map(function (row) { return row.jaccard_similarity; }).reverse() });
    chart.setOption({
      animationDuration: 550,
      legend: { top: 2, right: 6, itemWidth: 11, itemHeight: 7, textStyle: { color: "#53615d", fontSize: 11 } },
      grid: { left: 12, right: 30, top: 37, bottom: 14, containLabel: true },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: function (value) { return value == null ? "不可用" : Number(value).toFixed(4); }, textStyle: { fontSize: 12 } },
      xAxis: { type: "value", min: 0, max: 1, axisLabel: { color: "#75817b", fontSize: 10 }, splitLine: { lineStyle: { color: "rgba(20,45,42,.09)" } } },
      yAxis: { type: "category", data: categories, axisLine: { show: false }, axisTick: { show: false }, axisLabel: { color: "#243e39", fontSize: 11, width: 230, overflow: "truncate", fontFamily: "STSong, SimSun, serif" } },
      series: series
    }, true);
  }

  function renderSearch(data) {
    byId("searchEmpty").hidden = true;
    byId("searchResult").hidden = false;
    var query = data.query;
    byId("searchHeadline").textContent = "保留了 " + query.tokens.length + " 个有效词";
    byId("searchSummary").textContent = "词表覆盖率 " + Math.round(query.vocabulary_coverage * 100) + "% · 去除停用词 " + query.removed_stopwords.length + " 个 · 候选 " + (state.info ? state.info.title_count : "全部") + " 条";
    byId("queryTokens").innerHTML = query.tokens.length ? query.tokens.map(function (token) { return "<span>" + escapeHtml(token) + "</span>"; }).join("") : "<span>没有命中有效词</span>";
    if (data.cluster) {
      byId("queryCluster").textContent = "簇 " + data.cluster.id;
      byId("queryClusterTerms").innerHTML = data.cluster.top_terms.slice(0, 6).map(function (term) { return "<span>" + escapeHtml(term) + "</span>"; }).join("");
    } else {
      byId("queryCluster").textContent = "无法归属";
      byId("queryClusterTerms").innerHTML = "<span>零向量没有可靠的簇归属</span>";
    }
    var warning = byId("searchWarning");
    warning.hidden = !data.warning; warning.textContent = data.warning || "";
    byId("searchChartNote").textContent = data.cosine_available ? "按余弦分数排序" : "余弦不可用，按编辑相似度排序";
    renderSearchChart(data);
    byId("neighborList").innerHTML = data.results.map(function (row, index) {
      var scoreCards = [
        ["余弦", row.cosine_similarity, "cosine"], ["编辑相似度", row.edit_similarity, "edit"],
        ["Jaccard", row.jaccard_similarity, "jaccard"]
      ].map(function (item) {
        return '<div class="score-pair ' + item[2] + '"><small>' + item[0] + '</small><strong>' + fixed(item[1], 4) +
          '</strong><div class="score-bar"><i style="width:' + ((item[1] || 0) * 100).toFixed(1) + '%"></i></div></div>';
      }).join("");
      return '<li class="neighbor-item"><span class="neighbor-rank">' + String(index + 1).padStart(2, "0") +
        '</span><div class="neighbor-main"><h4>' + escapeHtml(row.title) + '</h4><div class="neighbor-meta"><span>' +
        escapeHtml(row.title_id) + '</span><span>' + row.publication_year + ' 年</span><span>簇 ' + row.cluster_id +
        '</span></div></div><div class="neighbor-scores">' + scoreCards + '</div></li>';
    }).join("");
    byId("searchResult").dataset.requestId = data.request_id;
  }

  function bindSearch() {
    byId("searchExample").addEventListener("click", function () {
      byId("searchTitle").value = "1982-2013 年青藏高原土壤呼吸的变化特征";
      byId("searchError").textContent = "";
      switchTab("search");
      byId("searchForm").requestSubmit();
    });
    byId("searchForm").addEventListener("submit", async function (event) {
      event.preventDefault();
      var title = byId("searchTitle").value.trim();
      byId("searchError").textContent = "";
      if (!title) { byId("searchError").textContent = "请先输入一条要检索的标题。"; return; }
      var button = byId("searchSubmit");
      button.disabled = true; button.querySelector("span").textContent = "正在检索";
      try {
        var data = await api("/api/similar", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: title, top_k: Number(byId("topK").value) }) });
        renderSearch(data);
      } catch (error) { byId("searchError").textContent = error.message; }
      finally { button.disabled = false; button.querySelector("span").textContent = "查找相近标题"; }
    });
  }

  function renderClusters(data) {
    state.clusterData = data;
    var sizes = Object.keys(data.cluster_sizes).map(Number).sort(function (a, b) { return a - b; });
    var values = sizes.map(function (id) { return data.cluster_sizes[String(id)]; });
    var minSize = Math.min.apply(null, values);
    var maxSize = Math.max.apply(null, values);
    var silhouette = state.info ? Number(state.info.silhouette) : null;
    byId("clusterNarrative").textContent = "K-means 在 " + (state.info ? state.info.vocabulary_size : "原始") + " 维 TF-IDF 空间中将 " + (state.info ? state.info.title_count : "全部") + " 条标题分为 " + data.k + " 簇。轮廓系数仅 " + (silhouette == null ? "—" : silhouette.toFixed(4)) + "，说明短标题的簇边界较弱；每簇 " + minSize + "～" + maxSize + " 条，结果更适合作为探索性主题概览。";
    var explained = data.explained_variance_ratio.reduce(function (sum, value) { return sum + value; }, 0) * 100;
    byId("svdVariance").textContent = "二维解释方差 " + explained.toFixed(1) + "%";
    byId("clusterCards").innerHTML = sizes.map(function (id) {
      var color = palette[id % palette.length];
      var terms = (data.cluster_top_terms[String(id)] || []).slice(0, 5).join(" · ");
      return '<div class="cluster-card"><span class="cluster-dot" style="background:' + color + '">' + id + '</span><div><strong>簇 ' + id + '</strong><small>' + escapeHtml(terms) + '</small></div><b>' + data.cluster_sizes[String(id)] + '</b></div>';
    }).join("");
    var series = sizes.map(function (id) {
      var color = palette[id % palette.length];
      return {
        name: "簇 " + id, type: "scatter", symbolSize: 8, itemStyle: { color: color, opacity: .78, borderColor: "#fbf8f0", borderWidth: .6 }, emphasis: { scale: 1.8, itemStyle: { opacity: 1 } },
        data: data.points.filter(function (point) { return point.cluster_id === id; }).map(function (point) { return [point.x, point.y, point.title, point.publication_year, point.title_id]; })
      };
    });
    var chart = chartFor("clusterChart");
    chart.setOption({
      animationDuration: 800,
      color: palette,
      legend: { type: "scroll", top: 5, left: 4, right: 4, itemWidth: 10, itemHeight: 10, textStyle: { color: "#53615d", fontSize: 11 } },
      grid: { left: 14, right: 18, top: 52, bottom: 17, containLabel: true },
      tooltip: { trigger: "item", padding: 11, backgroundColor: "#142d2a", borderWidth: 0, textStyle: { color: "#fbf8f0", fontSize: 12 }, formatter: function (params) {
        var value = params.value;
        return '<div style="max-width:270px;white-space:normal;line-height:1.6"><b style="color:' + params.color + '">簇 ' + escapeHtml(String(params.seriesName).replace("簇 ", "")) + '</b><br>' + escapeHtml(value[2]) + '<br><span style="opacity:.7">' + escapeHtml(value[4]) + ' · ' + escapeHtml(String(value[3])) + ' 年</span></div>';
      } },
      xAxis: { type: "value", name: "SVD 1", nameLocation: "middle", nameGap: 28, nameTextStyle: { color: "#75817b", fontSize: 10 }, axisLabel: { color: "#75817b", fontSize: 10, formatter: function (value) { return Number(value).toFixed(2); } }, splitLine: { lineStyle: { color: "rgba(20,45,42,.08)" } }, axisLine: { lineStyle: { color: "rgba(20,45,42,.25)" } } },
      yAxis: { type: "value", name: "SVD 2", nameTextStyle: { color: "#75817b", fontSize: 10 }, axisLabel: { color: "#75817b", fontSize: 10, formatter: function (value) { return Number(value).toFixed(2); } }, splitLine: { lineStyle: { color: "rgba(20,45,42,.08)" } }, axisLine: { lineStyle: { color: "rgba(20,45,42,.25)" } } },
      series: series
    }, true);
    chart.resize();
  }

  async function loadClusters() {
    if (state.clusterData || state.clusterLoading) { return; }
    state.clusterLoading = true;
    try {
      var data = await api("/api/clusters");
      renderClusters(data);
    } catch (error) {
      byId("clusterNarrative").textContent = "聚类结果加载失败：" + error.message;
      console.error(error);
    } finally { state.clusterLoading = false; }
  }

  document.addEventListener("DOMContentLoaded", function () {
    bindNavigation(); bindCompare(); bindSearch();
    refreshStatus().then(function () { loadClusters(); });
  });
})();
