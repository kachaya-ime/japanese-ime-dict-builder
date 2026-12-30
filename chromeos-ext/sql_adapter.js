// sql.js (SQLite WASM) adapter implementing the callbacks required by SpanExpandEngineWasm.
// Matches the exact schemas of span_dict.db (Schema v5) and reranker_dict.db (Mode B):
//   span_readings(reading, unigram_lp)
//   span_candidates(reading, rank, surface, priority, role_flag, role_mask, base_form)
//   vocab(w, id)
//   rerank_scores(id1, id2, score)

export class SqlJsDictAdapter {
  /**
   * @param {import('sql.js').Database} spanDb
   * @param {import('sql.js').Database} rerankerDb
   */
  constructor(spanDb, rerankerDb) {
    this.spanDb = spanDb;
    this.rerankerDb = rerankerDb;

    this.stmtReadingLogProb = spanDb.prepare(
      "SELECT unigram_lp FROM span_readings WHERE reading = ? LIMIT 1"
    );
    this.stmtCandidates = spanDb.prepare(
      "SELECT surface, base_form, priority, role_flag, role_mask FROM span_candidates WHERE reading = ? ORDER BY rank ASC"
    );
    this.stmtVocabId = rerankerDb.prepare(
      "SELECT id FROM vocab WHERE w = ? LIMIT 1"
    );
    this.stmtRerankScore = rerankerDb.prepare(
      "SELECT score FROM rerank_scores WHERE id1 = ? AND id2 = ? LIMIT 1"
    );

    this._vocabIdCache = new Map();
    this._numPairs = this._loadMetaNumber("num_pairs", 1);
  }

  _loadMetaNumber(key, fallback) {
    try {
      const stmt = this.rerankerDb.prepare(
        "SELECT value FROM meta WHERE key = ? LIMIT 1"
      );
      stmt.bind([key]);
      try {
        if (stmt.step()) {
          const v = Number(stmt.get()[0]);
          if (Number.isFinite(v) && v > 0) return v;
        }
      } finally {
        stmt.free();
      }
    } catch (_) {
      // ignore if meta table is absent
    }
    return fallback;
  }

  _getVocabId(word) {
    if (this._vocabIdCache.has(word)) {
      return this._vocabIdCache.get(word);
    }
    let id = null;
    this.stmtVocabId.bind([word]);
    try {
      if (this.stmtVocabId.step()) {
        id = Number(this.stmtVocabId.get()[0]);
      }
    } finally {
      this.stmtVocabId.reset();
    }
    if (this._vocabIdCache.size > 20000) {
      this._vocabIdCache.clear();
    }
    this._vocabIdCache.set(word, id);
    return id;
  }

  lookupReadingLogProb(reading) {
    this.stmtReadingLogProb.bind([reading]);
    try {
      if (this.stmtReadingLogProb.step()) {
        const val = this.stmtReadingLogProb.get()[0];
        return typeof val === "number" ? val : null;
      }
      return null;
    } finally {
      this.stmtReadingLogProb.reset();
    }
  }

  lookupCandidatesJson(reading) {
    const rows = [];
    this.stmtCandidates.bind([reading]);
    try {
      while (this.stmtCandidates.step()) {
        const [surface, base_form, priority, role_flag, role_mask] =
          this.stmtCandidates.get();
        rows.push({
          surface: String(surface ?? ""),
          base_form: String(base_form ?? ""),
          priority: Number(priority ?? 0),
          role_flag: Number(role_flag ?? 0),
          role_mask: Number(role_mask ?? 0),
        });
      }
    } finally {
      this.stmtCandidates.reset();
    }
    return JSON.stringify(rows);
  }

  totalTokens() {
    return this._numPairs;
  }

  wordCount(word) {
    return this._getVocabId(word) !== null ? 1 : 0;
  }

  coocCount(left, right) {
    const id1 = this._getVocabId(left);
    if (id1 === null) return 0;
    const id2 = this._getVocabId(right);
    if (id2 === null) return 0;
    this.stmtRerankScore.bind([id1, id2]);
    try {
      if (this.stmtRerankScore.step()) {
        return Number(this.stmtRerankScore.get()[0] ?? 0);
      }
      return 0;
    } finally {
      this.stmtRerankScore.reset();
    }
  }

  toWasmCallbacks() {
    return [
      (reading) => this.lookupReadingLogProb(reading),
      (reading) => this.lookupCandidatesJson(reading),
      () => this.totalTokens(),
      (word) => this.wordCount(word),
      (left, right) => this.coocCount(left, right),
    ];
  }
}
