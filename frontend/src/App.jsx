import React, { useState, useRef, useCallback } from 'react'
import './App.css'

const API_BASE = ''

const LABEL_COLORS = {
  O: '#30363d',
  INVOICE_ID: '#58a6ff',
  INVOICE_DATE: '#3fb950',
  CUSTOMER_NAME: '#a371f7',
  CUSTOMER_ADDRESS: '#79c0ff',
  CUSTOMER_GSTIN: '#ff7b72',
  SELLER_NAME: '#d2a8ff',
  SELLER_GSTIN: '#ffa657',
  SUBTOTAL: '#7ee787',
  CGST_AMOUNT: '#ffa657',
  SGST_AMOUNT: '#ffa657',
  IGST_AMOUNT: '#ffa657',
  NET_TOTAL: '#3fb950',
  AMOUNT_IN_WORDS: '#8b949e',
  BANK_NAME: '#79c0ff',
  ACCOUNT_NUMBER: '#a371f7',
  IFSC_CODE: '#ff7b72',
  ITEM_DESCRIPTION: '#8b949e',
  ITEM_HSN: '#d2a8ff',
  ITEM_QTY: '#7ee787',
  ITEM_RATE: '#ffa657',
  ITEM_AMOUNT: '#3fb950',
}

function InvoicePreview({ imageUrl, tokenPredictions, imageSize }) {
  const containerRef = useRef(null)
  const [dim, setDim] = useState({ w: 0, h: 0 })

  const onLoad = useCallback((e) => {
    const img = e.target
    setDim({ w: img.naturalWidth, h: img.naturalHeight })
  }, [])

  if (!imageUrl) return <div className="preview-placeholder">Upload an invoice (PDF or image)</div>

  const [imgW, imgH] = imageSize && imageSize[0] ? imageSize : [dim.w, dim.h]

  return (
    <div ref={containerRef} className="preview-wrap">
      <div className="preview-inner" style={{ position: 'relative', display: 'inline-block' }}>
        <img src={imageUrl} alt="Invoice" onLoad={onLoad} className="preview-img" />
        {imgW && imgH && tokenPredictions && tokenPredictions.length > 0 && (
          <svg
            className="bbox-overlay"
            width={imgW}
            height={imgH}
            style={{ position: 'absolute', left: 0, top: 0, pointerEvents: 'none' }}
          >
            {tokenPredictions.map((t, i) => {
              if (t.predicted_label === 'O') return null
              const [x1, y1, x2, y2] = t.bbox || [0, 0, 0, 0]
              const x = (x1 / 1000) * imgW
              const y = (y1 / 1000) * imgH
              const w = ((x2 - x1) / 1000) * imgW
              const h = ((y2 - y1) / 1000) * imgH
              const color = LABEL_COLORS[t.predicted_label] || '#58a6ff'
              return (
                <g key={i}>
                  <rect x={x} y={y} width={w} height={h} fill="none" stroke={color} strokeWidth={2} opacity={0.8} />
                  <title>{t.token} → {t.predicted_label} ({Math.round(t.confidence * 100)}%)</title>
                </g>
              )
            })}
          </svg>
        )}
      </div>
    </div>
  )
}

function FieldRow({ label, value, confidence, editable, onChange }) {
  const pct = Math.round((confidence || 0) * 100)
  return (
    <div className="field-row">
      <label className="field-label">{label}</label>
      <div className="field-value-wrap">
        {editable ? (
          <input
            type="text"
            className="field-input"
            value={value ?? ''}
            onChange={(e) => onChange?.(e.target.value)}
          />
        ) : (
          <span className="field-value">{value ?? '—'}</span>
        )}
        <div className="confidence-bar-wrap">
          <div className="confidence-bar" style={{ width: `${pct}%` }} />
          <span className="confidence-text">{pct}%</span>
        </div>
      </div>
    </div>
  )
}

export default function App() {
  const [file, setFile] = useState(null)
  const [imageUrl, setImageUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [editedFields, setEditedFields] = useState({})

  const handleFile = (e) => {
    const f = e.target?.files?.[0]
    if (!f) return
    setFile(f)
    setError(null)
    setResult(null)
    if (imageUrl) URL.revokeObjectURL(imageUrl)
    const url = f.type.startsWith('image/') ? URL.createObjectURL(f) : null
    setImageUrl(url)
  }

  const handleExtract = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch(`${API_BASE}/extract`, { method: 'POST', body: form })
      if (!res.ok) {
        const t = await res.text()
        throw new Error(t || res.statusText)
      }
      const data = await res.json()
      setResult(data)
      setEditedFields({})
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const fields = result?.fields ?? {}
  const tokenPredictions = result?.token_predictions ?? []
  const validation = result?.validation ?? []
  const warnings = result?.warnings ?? []
  const imageSize = result?.image_size
  const imagePreviewBase64 = result?.image_preview_base64
  const previewUrl = imagePreviewBase64 ? `data:image/png;base64,${imagePreviewBase64}` : imageUrl

  const displayValue = (key) => editedFields[key] !== undefined ? editedFields[key] : fields[key]?.value

  return (
    <div className="app">
      <header className="header">
        <h1>Invoice ML Extractor</h1>
        <p className="tagline">Layout-aware field extraction with confidence</p>
      </header>

      <div className="upload-bar">
        <input type="file" accept=".pdf,.png,.jpg,.jpeg,.tiff,.bmp" onChange={handleFile} className="file-input" />
        <button onClick={handleExtract} disabled={!file || loading} className="btn-primary">
          {loading ? 'Extracting…' : 'Extract fields'}
        </button>
        {error && <span className="error-msg">{error}</span>}
      </div>

      <div className="main">
        <section className="left-panel">
          <h2>Invoice preview</h2>
          <InvoicePreview
            imageUrl={previewUrl}
            tokenPredictions={tokenPredictions}
            imageSize={imageSize}
          />
        </section>

        <section className="right-panel">
          <h2>Extracted fields</h2>
          {Object.keys(fields).length === 0 && !result && (
            <p className="muted">Upload and run extraction to see fields.</p>
          )}
          {Object.keys(fields).length > 0 && (
            <div className="fields-list">
              {Object.entries(fields).map(([key, data]) => (
                <FieldRow
                  key={key}
                  label={key}
                  value={displayValue(key)}
                  confidence={data.confidence}
                  editable
                  onChange={(v) => setEditedFields((prev) => ({ ...prev, [key]: v }))}
                />
              ))}
            </div>
          )}

          {warnings.length > 0 && (
            <div className="validation-section">
              <h3>Validation warnings</h3>
              <ul className="warnings">
                {warnings.map((w, i) => (
                  <li key={i} className="warning-item">{w}</li>
                ))}
              </ul>
            </div>
          )}

          {validation.length > 0 && (
            <div className="validation-section">
              <h3>Totals check</h3>
              <ul className="validation-list">
                {validation.map((v, i) => (
                  <li key={i} className={v.status === 'MISMATCH' ? 'mismatch' : ''}>
                    {v.field}: {v.status} {v.model != null && `(model: ${v.model}, calculated: ${v.calculated})`}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
