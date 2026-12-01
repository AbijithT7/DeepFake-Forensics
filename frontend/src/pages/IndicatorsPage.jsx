import React from 'react';
import { useAnalysis } from '../context/AnalysisContext';
import { EmptyState, FacePicker, ModelTable, ResultNav, Verdict } from '../components/Shared';
import { percent, readable, reportVerdict } from '../services/format';

export function IndicatorsPage() {
  const { analysisResult: result, selectedFace: face } = useAnalysis();
  if (!result) return <EmptyState />;
  if (reportVerdict(result) === 'NO_FACE') return <EmptyState title="Face cannot be found">Upload an image with a visible human face.</EmptyState>;
  const details = face?.verdict_details || {};
  const adjusted = details.adjusted_scores || face?.available_scores || result.available_scores || {};
  return <div className="container workspace"><div className="page-heading heading-with-action"><div><h1>A little more detail.</h1><p>Inspect the per-signal scores and calibration metadata returned by the forensic pipeline.</p></div><FacePicker /></div><ResultNav />
    <div className="diagnostic-grid"><section className="surface-panel"><h2>Face & image</h2><dl className="detail-list"><div><dt>Detected faces</dt><dd>{result.faces_detected ?? 'Not available'}</dd></div><div><dt>Selected face</dt><dd>{face?.face_id > 0 ? `Face ${face.face_id}` : 'None detected'}</dd></div><div><dt>Face bounds (x, y, w, h)</dt><dd>{face?.box?.join(', ') || 'Not available'}</dd></div><div><dt>Quality result</dt><dd>{face?.quality_reason ? readable(face.quality_reason) : face?.face_id > 0 ? 'Face evaluated' : 'Not available'}</dd></div><div><dt>Confidence threshold</dt><dd>{percent(result.uncertainty_threshold)}</dd></div><div><dt>Compute device</dt><dd>{result.execution_device || 'Not available'}</dd></div></dl></section>
    <section className="surface-panel"><h2>Decision calibration</h2><dl className="detail-list"><div><dt>Active engine</dt><dd>{readable(result.active_verdict_engine || 'unified_forensics')}</dd></div><div><dt>Cutout framing</dt><dd>{details.is_cutout ? 'Detected (full-frame authenticity active)' : 'Standard photo/portrait'}</dd></div><div><dt>Verdict reason</dt><dd>{readable(face?.verdict_reason || result.verdict_reason)}</dd></div><div><dt>Decision rule</dt><dd>Unified evidence max with StyleGAN RVF10K calibration</dd></div></dl></section></div>
    {Object.keys(adjusted).length > 0 && <section className="routing-detail"><h2>Signal score breakdown</h2><div className="probability-list">{Object.entries(adjusted).sort(([, a], [, b]) => b - a).map(([label, value]) => <div key={label}><span>{readable(label)}</span><meter value={value} min="0" max="1" aria-label={`${readable(label)} fake score`} /><strong>{percent(value)}</strong></div>)}</div></section>}
    <div className="section-heading"><h2>Forensic signals</h2></div><ModelTable prediction={face} />
  </div>;
}
