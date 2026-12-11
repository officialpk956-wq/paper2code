export type LabMode = 'convolution' | 'attention' | 'linear';
export type LabConfig = { batch: number; size: number; channels: number; width: number; kernel: number; stride: number; padding: number; heads: number };
export type TensorStage = { name: string; shape: number[]; axes: string[]; formula: string; parameters: number; explanation: string };
export const defaults: LabConfig = { batch: 2, size: 8, channels: 16, width: 32, kernel: 3, stride: 1, padding: 1, heads: 4 };

/** Bounded, deterministic shape arithmetic; no model weights or inference are implied. */
export function tensorStages(mode: LabMode, c: LabConfig): TensorStage[] {
  if (Object.values(c).some(v => !Number.isInteger(v) || v < 0 || v > 256) || !c.batch || !c.size || !c.channels || !c.width || !c.kernel || !c.stride || !c.heads) throw new Error('Use positive integer dimensions (padding may be zero), at most 256.');
  const stage = (name: string, shape: number[], axes: string[], formula: string, parameters: number, explanation: string): TensorStage => ({ name, shape, axes, formula, parameters, explanation });
  const { batch: b, size: n, channels: d, width: w, kernel: k, stride: s, padding: p, heads: h } = c;
  if (mode === 'convolution') {
    const out = Math.floor((n + 2*p - k)/s) + 1;
    if (out < 1) throw new Error('Kernel exceeds the padded input.');
    const axes = ['Batch', 'Channels', 'Height', 'Width'];
    return [stage('Input', [b,d,n,n], axes, 'N × C × H × W', 0, 'A batch of square feature maps.'), stage('Convolution', [b,w,out,out], axes, '⌊(H + 2P − K) / S⌋ + 1', w*(d*k*k+1), 'Each output channel uses a learned kernel and bias.'), stage('ReLU', [b,w,out,out], axes, 'max(0, x)', 0, 'Activation changes values, not the tensor shape.'), stage('Global average pooling', [b,w], ['Batch','Channels'], 'mean over H, W', 0, 'Each feature map becomes one scalar.')];
  }
  if (mode === 'attention') {
    if (d % h !== 0) throw new Error('Model dimension must be divisible by the head count.');
    const a = ['Batch','Tokens','Features'];
    return [stage('Token embeddings', [b,n,d], a, 'B × T × D', 0, 'The input is an existing embedding tensor.'), stage('Query / key / value projection (each)', [b,h,n,d/h], ['Batch','Heads','Tokens','Head features'], 'Dhead = D / H', 3*d*(d+1), 'Three learned projections, split into heads.'), stage('Scaled attention scores', [b,h,n,n], ['Batch','Heads','Query tokens','Key tokens'], 'QKᵀ / √Dhead', 0, 'Every query scores every key.'), stage('Softmax weights', [b,h,n,n], ['Batch','Heads','Query tokens','Key tokens'], 'softmax over keys', 0, 'Each query’s weights sum to one.'), stage('Weighted value aggregation', [b,h,n,d/h], ['Batch','Heads','Tokens','Head features'], 'Attention × V', 0, 'Each query combines the value vectors.'), stage('Concatenate heads + projection', [b,n,d], a, 'concat(heads) × Wo + bo', d*(d+1), 'Merge the heads and project back to model width.')];
  }
  return [stage('Input', [b,d], ['Batch','Features'], 'B × D', 0, 'One feature vector per example.'), stage('Linear projection', [b,w], ['Batch','Features'], 'XWᵀ + b', w*(d+1), 'A dense transformation, including bias.'), stage('ReLU', [b,w], ['Batch','Features'], 'max(0, x)', 0, 'Nonlinearity preserves dimensions.')];
}
