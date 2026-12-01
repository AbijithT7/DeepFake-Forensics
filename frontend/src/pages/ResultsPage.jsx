import React from 'react';
import { ArrowRight, Plus, ScanFace } from 'lucide-react';
import { useAnalysis } from '../context/AnalysisContext';
import { EmptyState, ResultNav, Verdict, Notice } from '../components/Shared';
import { explainVerdict, isUnifiedEngine, percent, reportVerdict } from '../services/format';

export function ResultsPage() {
  const { analysisResult: result, resetAnalysis, navigateTo, systemHealth } = useAnalysis();
  if (!result) return <EmptyState />;
  const final = result.final_prediction;
  const verdict = reportVerdict(result);
  const hasFace = verdict !== 'NO_FACE';
  const portrait = result.originalImageBase64 || final.face_crop_base64;
  const earlier = systemHealth.active_verdict_engine && final.verdict_engine && systemHealth.active_verdict_engine !== final.verdict_engine;
  return <div className="container workspace">
    <div className="page-heading heading-with-action">
      <div><h1>Analysis result</h1><p className="filename">{result.imageMeta?.name}</p></div>
      <button className="button button-secondary" onClick={resetAnalysis}><Plus size={18} />New analysis</button>
    </div>
    <ResultNav />
    {earlier && <Notice>This saved report used an earlier detector. Upload the image again to run the current analysis.</Notice>}
    <section className="verdict-panel">
      <div className="result-portrait">{portrait ? <img src={portrait} alt="Analyzed image" /> : <ScanFace size={64} />}</div>
      <div className="verdict-content">
        <span className="muted">{hasFace ? 'Overall verdict' : 'Face detection'}</span>
        <Verdict value={verdict} large />
        <p>{explainVerdict(result)}</p>
        {hasFace && result.predictions?.some(face => face.quality_reason) && result.verdict_reason !== 'no_usable_face' && <p>{result.message}</p>}
        <div className="verdict-metrics">
          {hasFace && final.score != null && <div><span>{isUnifiedEngine(result.active_verdict_engine) ? 'Combined score' : 'Model score'}</span><strong>{percent(final.score)}</strong></div>}
          <div><span>Faces detected</span><strong>{result.faces_detected ?? '—'}</strong></div>
          {result.processingTimeSeconds != null && <div><span>Analysis time</span><strong>{result.processingTimeSeconds.toFixed(2)} s</strong></div>}
        </div>
      </div>
    </section>
    {hasFace && <div className="button-row verdict-actions">
      <button className="button button-secondary" onClick={() => navigateTo('report')}>View report</button>
      {result.predictions?.some(face => face.face_crop_base64) && <button className="button" onClick={() => navigateTo('explainability')}>Explore visual evidence <ArrowRight size={18} /></button>}
    </div>}
  </div>;
}
