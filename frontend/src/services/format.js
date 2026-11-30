export const modelNames = [
  ['authenticity', 'Authenticity classifier'], ['portrait_context', 'Portrait context'],
  ['efficientnet', 'EfficientNet-B0'], ['vit', 'Original ViT'], ['community_vit', 'Community Forensics ViT'], ['sbi', 'SBI EfficientNet-B4'], ['hybrid_srm', 'Hybrid SRM'], ['deepguard', 'DeepGuard'],
];
export const percent = value => typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : 'Not available';
export const formatBytes = size => !Number.isFinite(size) ? 'Not available' : size < 1024 * 1024 ? `${Math.round(size / 1024)} KB` : `${(size / (1024 * 1024)).toFixed(1)} MB`;
export const formatDate = value => value && !Number.isNaN(Date.parse(value)) ? new Date(value).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) : 'Not recorded';
export const readable = value => value ? String(value).replaceAll('_', ' ').toLowerCase().replace(/^./, char => char.toUpperCase()) : 'Not available';
export const verdictName = value => ({ REAL: 'Real', FAKE: 'Fake', INCONCLUSIVE: 'Inconclusive', NO_FACE: 'Face cannot be found' }[value] || 'Unavailable');
export const reportVerdict = result => result.faces_detected === 0 ? 'NO_FACE' : (result.final_prediction?.label || result.verdict);
export function explainVerdict(result) {
  const verdict = reportVerdict(result);
  if (verdict === 'NO_FACE') return 'Upload an image with a visible human face.';
  if (result.verdict_reason === 'no_usable_face') return 'The detected faces did not pass the quality check. Try a larger, sharper portrait.';
  if (result.active_verdict_engine !== 'face_ensemble') return result.message || readable(result.final_prediction.reason);
  if (verdict === 'FAKE') return 'The combined score indicates signs of generation or manipulation on a detected face.';
  if (verdict === 'REAL') return 'The combined score supports a genuine appearance for every detected face.';
  if (result.final_prediction.quality_reason) return 'A detected face could not be assessed. Try a clearer portrait.';
  if (result.verdict_reason?.endsWith('unavailable')) return 'The detector could not obtain all the scores needed to assess this face.';
  return 'The combined score was too close to call at the selected threshold.';
}
export function downloadFile(url, name) {
  const anchor = document.createElement('a');
  anchor.href = url; anchor.download = name;
  document.body.append(anchor); anchor.click(); anchor.remove();
}
export function downloadJson(data, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  downloadFile(url, name);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
