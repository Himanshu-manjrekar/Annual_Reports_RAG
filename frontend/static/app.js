(function () {
  var box = document.getElementById("progress");
  if (!box) return;
  var url = box.dataset.url;
  var labels = {queued: "Queued", extracting: "Extracting pages and tables", scanning: "Scanning pages",
    chunking: "Building chunks", embedding: "Embedding chunks", indexing: "Writing to Pinecone",
    done: "Done", failed: "Failed"};
  function tick() {
    fetch(url).then(function (r) { return r.json(); }).then(function (d) {
      var j = d.job || {};
      if (d.status === "ready" || d.status === "failed") { location.reload(); return; }
      document.getElementById("stage").textContent = labels[j.stage] || j.stage || "Working…";
      var pct = 0, text = "";
      if (j.stage === "embedding" || j.stage === "indexing") {
        pct = j.chunks_total ? 100 * j.chunks_indexed / j.chunks_total : 0;
        text = j.chunks_indexed + " of " + j.chunks_total + " chunks";
      } else {
        pct = j.pages_total ? 100 * j.pages_done / j.pages_total : 0;
        text = j.pages_done + " of " + j.pages_total + " pages, " + j.tables_found + " tables found";
      }
      document.getElementById("barfill").style.width = pct + "%";
      document.getElementById("counts").textContent = text;
      setTimeout(tick, 1500);
    }).catch(function () { setTimeout(tick, 3000); });
  }
  tick();
})();
