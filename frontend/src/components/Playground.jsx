import React, { useState } from 'react'
import axios from 'axios'
import {
  Send, ThumbsUp, ThumbsDown, Loader2,
  CheckCircle2, AlertCircle, Clock, FileText,
  Layers, ShieldCheck, ShieldAlert, ShieldX
} from 'lucide-react'

// ── Faithfulness verdict UI ────────────────────────────────────────────────

function FaithfulnessPanel({ faith }) {
  if (!faith) return null

  const { faithfulness_score, verdict, grounded_sentences, total_sentences, sentence_scores } = faith

  const verdictConfig = {
    High:   { icon: ShieldCheck, color: "green",  label: "High — answer is well grounded" },
    Medium: { icon: ShieldAlert, color: "yellow", label: "Medium — some sentences may be inferred" },
    Low:    { icon: ShieldX,     color: "red",    label: "Low — answer may contain hallucinations" },
  }
  const cfg = verdictConfig[verdict] || verdictConfig.Low
  const Icon = cfg.icon

  return (
    <div className={`bg-gray-800 rounded-lg border border-${cfg.color}-500/40 p-6`}>
      <h3 className="font-semibold mb-3 flex items-center gap-2">
        <Icon className={`w-5 h-5 text-${cfg.color}-400`} />
        Faithfulness Score
        <span className={`ml-auto text-2xl font-bold text-${cfg.color}-400`}>
          {(faithfulness_score * 100).toFixed(0)}%
        </span>
      </h3>

      {/* Progress bar */}
      <div className="w-full bg-gray-700 rounded-full h-2 mb-2">
        <div
          className={`bg-${cfg.color}-500 h-2 rounded-full transition-all duration-500`}
          style={{ width: `${faithfulness_score * 100}%` }}
        />
      </div>

      <p className={`text-sm text-${cfg.color}-300 mb-4`}>
        {cfg.label} — {grounded_sentences}/{total_sentences} sentences grounded in retrieved docs
      </p>

      {/* Per-sentence breakdown */}
      {sentence_scores && sentence_scores.length > 0 && (
        <div className="space-y-2">
          <p className="text-xs text-gray-400 font-medium uppercase tracking-wide">
            Sentence-level breakdown
          </p>
          {sentence_scores.map((s, i) => (
            <div
              key={i}
              className={`flex items-start gap-2 p-2 rounded text-xs
                ${s.grounded ? 'bg-green-900/20' : 'bg-red-900/20'}`}
            >
              <span className={s.grounded ? 'text-green-400' : 'text-red-400'}>
                {s.grounded ? '✓' : '✗'}
              </span>
              <span className="text-gray-300 flex-1">{s.sentence}</span>
              <span className={`shrink-0 font-mono ${s.grounded ? 'text-green-400' : 'text-red-400'}`}>
                {(s.max_similarity * 100).toFixed(0)}%
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

// ── Main Playground ────────────────────────────────────────────────────────

export default function Playground() {
  const [query, setQuery]   = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError]   = useState(null)

  const [config, setConfig] = useState({
    enable_hyde: true,
    enable_decomposition: true,
    enable_crag: true,
    enable_reranking: true,
    enable_learning: true,
  })

  const handleQuery = async () => {
    if (!query.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const resp = await axios.post('/api/query', { query: query.trim(), ...config })
      setResult(resp.data)
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Query failed')
    } finally {
      setLoading(false)
    }
  }

  const handleFeedback = async (positive) => {
    if (!result) return
    try {
      await axios.post('/api/feedback', {
        query: result.query,
        answer: result.answer,
        is_positive: positive,
      })
      alert(positive
        ? '✓ Positive feedback saved — system will learn from this across sessions!'
        : 'Feedback noted.')
    } catch {
      alert('Failed to submit feedback')
    }
  }

  const toggle = (key) => setConfig(p => ({ ...p, [key]: !p[key] }))

  const SAMPLES = [
    "What is RAG and how does it work?",
    "Compare HyDE and standard retrieval methods",
    "How does CRAG improve retrieval quality?",
    "Explain cross-encoder reranking vs bi-encoder",
    "What is faithfulness scoring in RAG?",
  ]

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

      {/* ── Query panel ── */}
      <div className="lg:col-span-2 space-y-6">
        <div className="bg-gray-800 rounded-lg border border-gray-700 p-6">
          <h2 className="text-xl font-semibold mb-4 flex items-center">
            <Send className="w-5 h-5 mr-2 text-blue-400" />
            Query Input
          </h2>

          <textarea
            value={query}
            onChange={e => setQuery(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && e.ctrlKey && handleQuery()}
            placeholder="Ask anything about RAG, distributed systems, or AI..."
            className="w-full h-32 px-4 py-3 bg-gray-900 border border-gray-600 rounded-lg
                       text-gray-100 placeholder-gray-500 focus:outline-none focus:ring-2
                       focus:ring-blue-500 resize-none"
          />

          <div className="flex items-center justify-between mt-3">
            <button
              onClick={handleQuery}
              disabled={loading || !query.trim()}
              className="px-6 py-3 bg-gradient-to-r from-blue-500 to-purple-600 text-white
                         rounded-lg font-medium hover:from-blue-600 hover:to-purple-700
                         disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2"
            >
              {loading
                ? <><Loader2 className="w-5 h-5 animate-spin" /><span>Processing…</span></>
                : <><Send className="w-5 h-5" /><span>Submit Query</span></>}
            </button>
            <span className="text-sm text-gray-400">Ctrl+Enter to submit</span>
          </div>

          {/* Sample queries */}
          <div className="mt-4 pt-4 border-t border-gray-700">
            <p className="text-sm text-gray-400 mb-2">Samples:</p>
            <div className="flex flex-wrap gap-2">
              {SAMPLES.map((s, i) => (
                <button key={i} onClick={() => setQuery(s)}
                  className="text-xs px-3 py-1 bg-gray-700 hover:bg-gray-600 rounded-full text-gray-300">
                  {s}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Error */}
        {error && (
          <div className="bg-red-900/20 border border-red-500/50 rounded-lg p-6 flex gap-3">
            <AlertCircle className="w-5 h-5 text-red-400 mt-0.5 shrink-0" />
            <div>
              <p className="font-semibold text-red-400">Error</p>
              <p className="text-sm text-gray-300">{error}</p>
            </div>
          </div>
        )}

        {/* Results */}
        {result && (
          <div className="space-y-4">
            {/* Answer */}
            <div className="bg-gray-800 rounded-lg border border-gray-700 p-6">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-xl font-semibold flex items-center">
                  <CheckCircle2 className="w-5 h-5 mr-2 text-green-400" />
                  Answer
                </h2>
                <div className="flex gap-2">
                  <button onClick={() => handleFeedback(true)}
                    className="p-2 hover:bg-green-500/20 rounded-lg group" title="Good answer">
                    <ThumbsUp className="w-5 h-5 text-gray-400 group-hover:text-green-400" />
                  </button>
                  <button onClick={() => handleFeedback(false)}
                    className="p-2 hover:bg-red-500/20 rounded-lg group" title="Bad answer">
                    <ThumbsDown className="w-5 h-5 text-gray-400 group-hover:text-red-400" />
                  </button>
                </div>
              </div>
              <p className="text-gray-200 leading-relaxed whitespace-pre-wrap">{result.answer}</p>
            </div>

            {/* Faithfulness panel — NEW */}
            <FaithfulnessPanel faith={result.faithfulness} />

            {/* Metrics row */}
            <div className="grid grid-cols-3 gap-4">
              {[
                { label: "Processing Time", value: `${result.processing_time}s`, color: "blue", Icon: Clock },
                { label: "Documents",       value: `${result.documents_retrieved} → ${result.final_documents}`, color: "purple", Icon: FileText },
                { label: "Techniques",      value: `${result.techniques_used.length} active`, color: "green", Icon: Layers },
              ].map(({ label, value, color, Icon }) => (
                <div key={label} className="bg-gray-800 rounded-lg border border-gray-700 p-4">
                  <div className={`flex items-center gap-2 text-${color}-400 mb-2`}>
                    <Icon className="w-4 h-4" />
                    <span className="font-semibold text-sm">{label}</span>
                  </div>
                  <p className="text-2xl font-bold">{value}</p>
                </div>
              ))}
            </div>

            {/* Techniques tags */}
            <div className="bg-gray-800 rounded-lg border border-gray-700 p-6">
              <h3 className="font-semibold mb-3">Techniques Applied</h3>
              <div className="flex flex-wrap gap-2">
                {result.techniques_used.length > 0
                  ? result.techniques_used.map((t, i) => (
                    <span key={i}
                      className="px-3 py-1 bg-blue-500/20 text-blue-300 rounded-full text-sm border border-blue-500/30">
                      {t}
                    </span>
                  ))
                  : <span className="text-gray-400 text-sm">Standard retrieval only</span>}
              </div>
            </div>

            {/* Retrieved docs */}
            {result.document_contents?.length > 0 && (
              <div className="bg-gray-800 rounded-lg border border-gray-700 p-6">
                <h3 className="font-semibold mb-3">Top Retrieved Documents</h3>
                <div className="space-y-3">
                  {result.document_contents.map((doc, i) => (
                    <div key={i} className="bg-gray-900 rounded-lg p-4 border border-gray-700">
                      <span className="px-2 py-0.5 bg-gray-700 text-gray-300 rounded text-xs font-mono mr-2">
                        Doc {i + 1}
                      </span>
                      <p className="text-sm text-gray-400 mt-2">{doc}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* ── Config panel ── */}
      <div>
        <div className="bg-gray-800 rounded-lg border border-gray-700 p-6 sticky top-6">
          <h2 className="text-xl font-semibold mb-4">Configuration</h2>
          <div className="space-y-4">
            {[
              { key: 'enable_hyde',          label: 'HyDE',                   desc: 'Hypothetical Document Embeddings' },
              { key: 'enable_decomposition', label: 'Query Decomposition',     desc: 'Break complex queries into sub-queries' },
              { key: 'enable_crag',          label: 'CRAG',                   desc: 'Corrective relevance grading + re-retrieval' },
              { key: 'enable_reranking',     label: 'Cross-Encoder Reranking', desc: 'Precision document scoring' },
              { key: 'enable_learning',      label: 'Dynamic Learning',        desc: 'Few-shot from persisted feedback' },
            ].map(({ key, label, desc }) => (
              <div key={key} className="flex items-start gap-3">
                <button
                  onClick={() => toggle(key)}
                  className={`mt-0.5 w-11 h-6 rounded-full transition-colors relative
                    ${config[key] ? 'bg-blue-500' : 'bg-gray-600'}`}
                >
                  <div className={`absolute top-1 w-4 h-4 bg-white rounded-full transition-transform
                    ${config[key] ? 'left-6' : 'left-1'}`} />
                </button>
                <div>
                  <p className="font-medium text-sm">{label}</p>
                  <p className="text-xs text-gray-400">{desc}</p>
                </div>
              </div>
            ))}
          </div>
          <p className="text-xs text-gray-500 mt-6 pt-4 border-t border-gray-700">
            Faithfulness scoring runs on every query automatically — it uses local
            embeddings and adds no API cost.
          </p>
        </div>
      </div>
    </div>
  )
}
