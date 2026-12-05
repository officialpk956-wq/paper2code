// Pure data + helpers for architecture/system diagrams.
// NOT a client module — safe to import from server components (paper &
// system-design detail pages) as well as the client ArchDiagram.

export type GenBlock = { label: string; sub?: string; accent?: string };

// Linear block-flow definitions for architectures / systems that don't have a
// hand-drawn diagram. Keep labels short so they fit the boxes.
export const GENERIC_FLOWS: Record<string, GenBlock[]> = {
  // ── architectures ─────────────────────────────────────────────
  cnn: [
    { label: 'Input', sub: 'Image', accent: '#E9C6B8' },
    { label: 'Conv', sub: '+ ReLU', accent: '#D4825E' },
    { label: 'MaxPool', accent: '#D4825E' },
    { label: 'Conv', sub: '+ ReLU', accent: '#D4825E' },
    { label: 'MaxPool', accent: '#D4825E' },
    { label: 'Flatten', accent: '#D4825E' },
    { label: 'FC', accent: '#D4825E' },
    { label: 'Softmax', sub: 'Class', accent: '#7DB37D' },
  ],
  gan: [
    { label: 'Noise z', accent: '#E9C6B8' },
    { label: 'Generator', accent: '#D4825E' },
    { label: 'Fake', sub: 'Image', accent: '#D4825E' },
    { label: 'Discrim.', accent: '#CB986C' },
    { label: 'Real / Fake', accent: '#7DB37D' },
  ],
  diffusion: [
    { label: 'Noise', sub: 'x_T', accent: '#E9C6B8' },
    { label: 'U-Net', sub: 'denoise ×T', accent: '#D4825E' },
    { label: 'Latent', sub: 'x_0', accent: '#D4825E' },
    { label: 'Decoder', accent: '#D4825E' },
    { label: 'Image', accent: '#7DB37D' },
  ],
  lstm: [
    { label: 'Input', accent: '#E9C6B8' },
    { label: 'Embedding', accent: '#D4825E' },
    { label: 'LSTM', sub: '×T steps', accent: '#D4825E' },
    { label: 'Hidden', sub: 'state', accent: '#D4825E' },
    { label: 'Dense', accent: '#D4825E' },
    { label: 'Output', accent: '#7DB37D' },
  ],
  clip: [
    { label: 'Image', accent: '#E9C6B8' },
    { label: 'Image', sub: 'Encoder', accent: '#D4825E' },
    { label: 'Contrastive', sub: 'align', accent: '#D4825E' },
    { label: 'Text', sub: 'Encoder', accent: '#D4825E' },
    { label: 'Text', accent: '#CB986C' },
  ],
  autoencoder: [
    { label: 'Input', accent: '#E9C6B8' },
    { label: 'Encoder', accent: '#D4825E' },
    { label: 'Latent z', accent: '#D4825E' },
    { label: 'Decoder', accent: '#D4825E' },
    { label: 'Recon', accent: '#7DB37D' },
  ],
  seq2seq: [
    { label: 'Input', accent: '#E9C6B8' },
    { label: 'Encoder', sub: 'RNN', accent: '#D4825E' },
    { label: 'Attention', accent: '#D4825E' },
    { label: 'Decoder', sub: 'RNN', accent: '#D4825E' },
    { label: 'Output', accent: '#7DB37D' },
  ],
  transformer: [
    { label: 'Tokens', sub: 'sequence', accent: '#E9C6B8' },
    { label: 'Embedding', sub: '+ position', accent: '#D4825E' },
    { label: 'Self-Attn', sub: 'multi-head', accent: '#D4825E' },
    { label: 'Add & Norm', accent: '#D4825E' },
    { label: 'Feed Forward', sub: 'MLP', accent: '#D4825E' },
    { label: 'Add & Norm', accent: '#D4825E' },
    { label: 'Output', sub: 'contextual', accent: '#7DB37D' },
  ],
  resnet: [
    { label: 'Image', sub: 'H×W×3', accent: '#E9C6B8' },
    { label: 'Stem', sub: 'conv + pool', accent: '#D4825E' },
    { label: 'Residual', sub: 'stage 1', accent: '#D4825E' },
    { label: 'Residual', sub: 'stages 2–4', accent: '#D4825E' },
    { label: 'Skip Paths', sub: 'identity', accent: '#CB986C' },
    { label: 'Global Pool', accent: '#D4825E' },
    { label: 'Classes', sub: 'softmax', accent: '#7DB37D' },
  ],
  bert: [
    { label: 'Tokens', sub: '[CLS] … [SEP]', accent: '#E9C6B8' },
    { label: 'Embeddings', sub: 'token + pos + seg', accent: '#D4825E' },
    { label: 'Bi-Attn', sub: 'encoder ×L', accent: '#D4825E' },
    { label: 'Feed Forward', sub: '+ residual', accent: '#D4825E' },
    { label: 'Context', sub: 'all tokens', accent: '#D4825E' },
    { label: 'Task Head', sub: 'MLM / classify', accent: '#CB986C' },
    { label: 'Prediction', accent: '#7DB37D' },
  ],
  vit: [
    { label: 'Image', sub: 'H×W×3', accent: '#E9C6B8' },
    { label: 'Patches', sub: 'P×P', accent: '#D4825E' },
    { label: 'Patch Embed', sub: '+ position', accent: '#D4825E' },
    { label: 'Transformer', sub: 'encoder ×L', accent: '#D4825E' },
    { label: 'CLS Token', sub: 'global feature', accent: '#D4825E' },
    { label: 'MLP Head', accent: '#CB986C' },
    { label: 'Classes', accent: '#7DB37D' },
  ],
  llama: [
    { label: 'Tokens', accent: '#E9C6B8' },
    { label: 'Embedding', accent: '#D4825E' },
    { label: 'RMSNorm', accent: '#D4825E' },
    { label: 'RoPE Attn', sub: 'causal', accent: '#D4825E' },
    { label: 'SwiGLU', sub: 'feed forward', accent: '#D4825E' },
    { label: 'LM Head', accent: '#CB986C' },
    { label: 'Next Token', accent: '#7DB37D' },
  ],
  rlhf: [
    { label: 'Prompt', accent: '#E9C6B8' },
    { label: 'Policy LLM', sub: 'response', accent: '#D4825E' },
    { label: 'Human Prefs', sub: 'rank pairs', accent: '#CB986C' },
    { label: 'Reward Model', sub: 'score', accent: '#D4825E' },
    { label: 'PPO Update', sub: '+ KL penalty', accent: '#D4825E' },
    { label: 'Aligned LLM', accent: '#7DB37D' },
  ],
  gpt: [
    { label: 'Tokens', sub: 'prompt', accent: '#E9C6B8' },
    { label: 'Embedding', sub: '+ position', accent: '#D4825E' },
    { label: 'Causal Attn', sub: 'decoder ×L', accent: '#D4825E' },
    { label: 'Feed Forward', sub: '+ residual', accent: '#D4825E' },
    { label: 'LM Head', sub: 'vocab logits', accent: '#CB986C' },
    { label: 'Next Token', sub: 'autoregressive', accent: '#7DB37D' },
  ],
  moe: [
    { label: 'Tokens', accent: '#E9C6B8' },
    { label: 'Router', sub: 'top-k', accent: '#D4825E' },
    { label: 'Experts', sub: 'sparse MLPs', accent: '#D4825E' },
    { label: 'Weighted Mix', sub: 'gate scores', accent: '#D4825E' },
    { label: 'Residual', sub: '+ norm', accent: '#CB986C' },
    { label: 'Output', accent: '#7DB37D' },
  ],
  mamba: [
    { label: 'Tokens', accent: '#E9C6B8' },
    { label: 'Projection', sub: 'expand', accent: '#D4825E' },
    { label: 'Conv1D', sub: 'local context', accent: '#D4825E' },
    { label: 'Selective SSM', sub: 'state scan', accent: '#D4825E' },
    { label: 'Gate', sub: 'input-aware', accent: '#D4825E' },
    { label: 'Projection', sub: '+ residual', accent: '#CB986C' },
    { label: 'Output', accent: '#7DB37D' },
  ],
  gnn: [
    { label: 'Graph', sub: 'nodes + edges', accent: '#E9C6B8' },
    { label: 'Node Embed', accent: '#D4825E' },
    { label: 'Messages', sub: 'from neighbors', accent: '#D4825E' },
    { label: 'Aggregate', sub: 'sum / attn', accent: '#D4825E' },
    { label: 'Node Update', sub: 'MLP', accent: '#D4825E' },
    { label: 'Readout', sub: 'node / graph', accent: '#CB986C' },
    { label: 'Prediction', accent: '#7DB37D' },
  ],
  encdec: [
    { label: 'Input Tokens', accent: '#E9C6B8' },
    { label: 'Encoder', sub: 'bidirectional', accent: '#D4825E' },
    { label: 'Memory', sub: 'context states', accent: '#D4825E' },
    { label: 'Cross-Attn', sub: 'condition', accent: '#D4825E' },
    { label: 'Decoder', sub: 'autoregressive', accent: '#D4825E' },
    { label: 'LM Head', accent: '#CB986C' },
    { label: 'Output Tokens', accent: '#7DB37D' },
  ],
  vae: [
    { label: 'Input', sub: 'x', accent: '#E9C6B8' },
    { label: 'Encoder', sub: 'q(z|x)', accent: '#D4825E' },
    { label: 'μ and σ', sub: 'distribution', accent: '#D4825E' },
    { label: 'Sample z', sub: 'reparameterize', accent: '#CB986C' },
    { label: 'Decoder', sub: 'p(x|z)', accent: '#D4825E' },
    { label: 'Reconstruction', accent: '#7DB37D' },
  ],
  unet: [
    { label: 'Image', accent: '#E9C6B8' },
    { label: 'Down Block', sub: 'encode', accent: '#D4825E' },
    { label: 'Down Block', sub: 'encode', accent: '#D4825E' },
    { label: 'Bottleneck', accent: '#D4825E' },
    { label: 'Up Block', sub: '+ skip', accent: '#D4825E' },
    { label: 'Up Block', sub: '+ skip', accent: '#D4825E' },
    { label: 'Pixel Mask', accent: '#7DB37D' },
  ],
  gru: [
    { label: 'Sequence', sub: 'x₁…xₜ', accent: '#E9C6B8' },
    { label: 'Embedding', accent: '#D4825E' },
    { label: 'Reset Gate', accent: '#D4825E' },
    { label: 'Update Gate', accent: '#D4825E' },
    { label: 'Hidden State', sub: 'hₜ', accent: '#D4825E' },
    { label: 'Dense Head', accent: '#CB986C' },
    { label: 'Output', accent: '#7DB37D' },
  ],
  'object-detection': [
    { label: 'Image', sub: 'H×W×3', accent: '#E9C6B8' },
    { label: 'Backbone', sub: 'CNN / ViT', accent: '#D4825E' },
    { label: 'Neck', sub: 'FPN', accent: '#D4825E' },
    { label: 'Detection Head', sub: 'class + box', accent: '#D4825E' },
    { label: 'NMS', sub: 'deduplicate', accent: '#CB986C' },
    { label: 'Boxes', sub: 'labels + scores', accent: '#7DB37D' },
  ],
  'rl-policy': [
    { label: 'State', sub: 'observation', accent: '#E9C6B8' },
    { label: 'Encoder', sub: 'features', accent: '#D4825E' },
    { label: 'Policy', sub: 'action scores', accent: '#D4825E' },
    { label: 'Environment', sub: 'transition', accent: '#D4825E' },
    { label: 'Reward', sub: 'learning signal', accent: '#CB986C' },
    { label: 'Update', sub: 'policy / value', accent: '#D4825E' },
    { label: 'Action', accent: '#7DB37D' },
  ],
  vlm: [
    { label: 'Image', accent: '#E9C6B8' },
    { label: 'Vision Encoder', sub: 'visual tokens', accent: '#D4825E' },
    { label: 'Projector', sub: 'align spaces', accent: '#D4825E' },
    { label: 'Text Tokens', sub: 'prompt', accent: '#CB986C' },
    { label: 'Language Model', sub: 'cross-modal', accent: '#D4825E' },
    { label: 'Response', sub: 'text / action', accent: '#7DB37D' },
  ],
  embedding: [
    { label: 'Token', sub: 'word / subword', accent: '#E9C6B8' },
    { label: 'Context', sub: 'window / corpus', accent: '#D4825E' },
    { label: 'Objective', sub: 'predict / co-occur', accent: '#D4825E' },
    { label: 'Embedding Table', sub: 'dense vectors', accent: '#D4825E' },
    { label: 'Vector', sub: 'semantic space', accent: '#7DB37D' },
  ],
  speech: [
    { label: 'Audio', sub: 'waveform', accent: '#E9C6B8' },
    { label: 'Log-Mel', sub: 'spectrogram', accent: '#D4825E' },
    { label: 'Audio Encoder', sub: 'Transformer', accent: '#D4825E' },
    { label: 'Text Decoder', sub: 'autoregressive', accent: '#D4825E' },
    { label: 'Tokens', sub: 'transcript', accent: '#7DB37D' },
  ],
  agent: [
    { label: 'Goal', sub: 'user request', accent: '#E9C6B8' },
    { label: 'Planner', sub: 'reason + decide', accent: '#D4825E' },
    { label: 'Tool Router', sub: 'select action', accent: '#D4825E' },
    { label: 'Tool / Env', sub: 'execute', accent: '#D4825E' },
    { label: 'Observation', sub: 'result', accent: '#CB986C' },
    { label: 'Memory', sub: 'update context', accent: '#D4825E' },
    { label: 'Response', accent: '#7DB37D' },
  ],
  'training-system': [
    { label: 'Dataset', sub: 'sharded batches', accent: '#E9C6B8' },
    { label: 'Workers', sub: 'CPU / GPU', accent: '#D4825E' },
    { label: 'Forward', sub: 'model shards', accent: '#D4825E' },
    { label: 'Backward', sub: 'gradients', accent: '#D4825E' },
    { label: 'Collective', sub: 'sync / reduce', accent: '#CB986C' },
    { label: 'Optimizer', sub: 'update weights', accent: '#D4825E' },
    { label: 'Checkpoint', accent: '#7DB37D' },
  ],
  '3d-vision': [
    { label: 'Images', sub: 'multi-view', accent: '#E9C6B8' },
    { label: 'Camera Rays', sub: 'origin + direction', accent: '#D4825E' },
    { label: 'Scene Model', sub: 'field / Gaussians', accent: '#D4825E' },
    { label: 'Renderer', sub: 'project + blend', accent: '#D4825E' },
    { label: 'Image Loss', sub: 'optimize scene', accent: '#CB986C' },
    { label: 'Novel View', accent: '#7DB37D' },
  ],
  'paper-method': [
    { label: 'Problem', sub: 'research question', accent: '#E9C6B8' },
    { label: 'Data', sub: 'inputs', accent: '#D4825E' },
    { label: 'Method', sub: 'core idea', accent: '#D4825E' },
    { label: 'Objective', sub: 'learning signal', accent: '#D4825E' },
    { label: 'Training', sub: 'optimization', accent: '#CB986C' },
    { label: 'Evaluation', sub: 'metrics', accent: '#D4825E' },
    { label: 'Result', sub: 'findings', accent: '#7DB37D' },
  ],
  // ── system-design pipelines ───────────────────────────────────
  rag: [
    { label: 'Query', accent: '#E9C6B8' },
    { label: 'Embed', accent: '#D4825E' },
    { label: 'Vector', sub: 'Search', accent: '#D4825E' },
    { label: 'Retrieve', sub: 'top-k', accent: '#D4825E' },
    { label: 'LLM', accent: '#CB986C' },
    { label: 'Answer', accent: '#7DB37D' },
  ],
  'vector-search': [
    { label: 'Docs', accent: '#E9C6B8' },
    { label: 'Embed', accent: '#D4825E' },
    { label: 'Index', sub: 'HNSW', accent: '#D4825E' },
    { label: 'ANN', sub: 'search', accent: '#D4825E' },
    { label: 'Results', accent: '#7DB37D' },
  ],
  'llm-serving': [
    { label: 'Request', accent: '#E9C6B8' },
    { label: 'Router', accent: '#D4825E' },
    { label: 'KV Cache', accent: '#D4825E' },
    { label: 'GPU', sub: 'batch', accent: '#D4825E' },
    { label: 'Stream', sub: 'tokens', accent: '#CB986C' },
    { label: 'Response', accent: '#7DB37D' },
  ],
  recommender: [
    { label: 'User', accent: '#E9C6B8' },
    { label: 'Features', accent: '#D4825E' },
    { label: 'Candidates', accent: '#D4825E' },
    { label: 'Ranking', accent: '#D4825E' },
    { label: 'Re-rank', accent: '#CB986C' },
    { label: 'Feed', accent: '#7DB37D' },
  ],
  'sd-default': [
    { label: 'Client', accent: '#E9C6B8' },
    { label: 'API', sub: 'Gateway', accent: '#D4825E' },
    { label: 'Service', accent: '#D4825E' },
    { label: 'Model', accent: '#D4825E' },
    { label: 'Store', accent: '#CB986C' },
    { label: 'Response', accent: '#7DB37D' },
  ],
};

/** Map a paper id/slug to a diagram slug via keyword matching. */
export function paperToArchSlug(id: string): string | null {
  const s = id.toLowerCase();
  const is = (...slugs: string[]) => slugs.includes(s);

  // Exact architecture families come first so hybrid names are not captured
  // by broader paper-title keyword rules below.
  if (is('r-cnn', 'fast-r-cnn', 'faster-r-cnn', 'mask-r-cnn', 'fpn', 'retinanet', 'ssd', 'yolo-v1', 'yolo-v2', 'yolo-v3', 'yolo-v4', 'yolo-v5', 'yolov8', 'detr', 'deformable-detr', 'rt-detr', 'fcos', 'centernet', 'cornernet', 'efficientdet')) return 'object-detection';
  if (is('dqn', 'double-dqn', 'dueling-dqn', 'rainbow', 'ddpg', 'td3', 'sac', 'ppo', 'trpo', 'a3c', 'dreamer', 'muzero', 'alphago', 'alphazero', 'decision-transformer', 'gato')) return 'rl-policy';
  if (is('blip', 'blip-2', 'coca', 'flamingo', 'cogvlm', 'llava', 'llava-1-5', 'minigpt-4', 'instructblip', 'gpt-4v', 'gpt-4o', 'gemini', 'gemini-1-0', 'gemini-1-5', 'seamlessm4t')) return 'vlm';
  if (is('word2vec', 'glove', 'fasttext')) return 'embedding';
  if (s === 'whisper') return 'speech';
  if (is('gcn', 'gat', 'gatv2', 'gin', 'graphsage', 'chebnet', 'mpnn', 'graphgps', 'graphormer', 'graph-transformer', 'diffpool', 'pinsage', 'r-gcn', 'deepwalk', 'node2vec', 'transe')) return 'gnn';
  if (is('vit', 'deit', 'beit', 'swin', 'swin-transformer', 'swin-v2', 'cvt', 'pvt', 'maxvit', 'mae', 'dino', 'dit')) return 'vit';
  if (is('unet', 'u-net', 'u-net-2', 'attention-u-net', 'fcn', 'segnet', 'deeplab-v1', 'deeplab-v2', 'deeplab-v3', 'deeplab-v3-2', 'deeplabv3plus', 'pspnet', 'segformer', 'sam', 'sam-2', 'mask2former', 'panoptic-fpn')) return 'unet';
  if (is('resnet', 'resnext', 'wideresnet')) return 'resnet';
  if (is('bert', 'albert', 'roberta', 'distilbert', 'deberta', 'electra', 'xlnet', 'xlm', 'xlm-roberta', 'elmo')) return 'bert';
  if (is('gpt', 'gpt-1', 'gpt-2', 'gpt-3', 'gpt-4', 'bloom', 'opt', 'gopher', 'codex', 'falcon', 'mistral-7b', 'phi-2', 'qwen', 'palm', 'palm-2', 'chinchilla', 'deepseek-v2', 'rwkv', 'transformer-xl')) return 'gpt';
  if (is('llama', 'llama-2', 'llama-3')) return 'llama';
  if (is('moe', 'mixtral-8x7b')) return 'moe';
  if (is('mamba', 's4')) return 'mamba';
  if (is('ae')) return 'autoencoder';
  if (is('vae')) return 'vae';
  if (is('seq2seq', 'attention-seq2seq')) return 'seq2seq';
  if (is('bart', 't5')) return 'encdec';
  if (s === 'lstm') return 'lstm';
  if (is('gru', 'rnn', 'bi-directional-rnn')) return 'gru';
  if (is('clip', 'align', 'imagebind')) return 'clip';
  if (is('ncf', 'deepfm', 'dlrm', 'din', 'dien', 'wide-and-deep', 'two-tower-model', 'sasrec', 'bert4rec', 'autoint', 'matrix-factorization')) return 'recommender';
  if (is('gan', 'dcgan', 'wgan', 'wgan-gp', 'conditional-gan', 'cyclegan', 'pix2pix', 'progan', 'stylegan', 'stylegan2', 'stylegan3', 'biggan', 'gaugan-spade', 'vqgan')) return 'gan';
  if (is('diffusion', 'ddpm', 'ddim', 'score-sde', 'ldm', 'stable-diffusion', 'stable-diffusion-3', 'sdxl', 'imagen', 'dall-e', 'dall-e-2', 'dall-e-3', 'flux', 'consistency-models', 'controlnet', 'svd')) return 'diffusion';
  if (is('alexnet', 'lenet', 'lenet-5', 'zfnet', 'vgg16', 'vgg19', 'vggnet', 'googlenet', 'googlenet-inception-v1', 'inception-v2-v3', 'inceptionv3', 'inception-v4-inception-resnet', 'xception', 'densenet', 'senet', 'squeezenet', 'shufflenet', 'shufflenet-v2', 'mobilenet-v1', 'mobilenet-v2', 'mobilenet-v3', 'efficientnet', 'efficientnetv2', 'regnet', 'nasnet', 'convnext', 'convnext-v2', 'darts', 'dcn', 'dcn-v2', 'wavenet', 'tcn')) return 'cnn';

  // Paper-title routing. These shared families keep standalone research pages
  // diagrammed without introducing bespoke data for individual papers.
  if (s.includes('retrieval') || s.includes('rag-') || s.includes('-rag') || s.includes('passage') || s.includes('nearest-neighbor') || s.includes('hnsw') || s.includes('faiss')) return 'rag';
  if (s.includes('agent') || s.includes('toolformer') || s.includes('toolbench') || s.includes('voyager') || s.includes('swe-bench') || s.includes('gorilla') || s.includes('codeact') || s.includes('tree-of-thoughts') || s.includes('chain-of-thought') || s.includes('self-consistency') || s.includes('react-synergizing') || s.includes('lats-language')) return 'agent';
  if (s.includes('distributed') || s.includes('parallelism') || s.includes('deepspeed') || s.includes('megatron') || s.includes('gpipe') || s.includes('pipedream') || s.includes('fully-sharded') || s.includes('zero-memory') || s.includes('tensorflow') || s.includes('pytorch') || s.includes('jax-') || s.includes('onnx') || s.includes('triton') || s.includes('cudnn')) return 'training-system';
  if (s.includes('serving') || s.includes('inference') || s.includes('pagedattention') || s.includes('tensorrt') || s.includes('orca-')) return 'llm-serving';
  if (s.includes('radiance-field') || s.includes('nerf') || s.includes('gaussian-splatting')) return '3d-vision';
  if (s.includes('object-detection') || s.includes('r-cnn') || s.includes('retinanet') || s.includes('you-only-look-once')) return 'object-detection';
  if (s.includes('reinforcement-learning') || s.includes('actor-critic') || s.includes('soft-actor-critic') || s.includes('alphago') || s.includes('alphazero') || s.includes('muzero') || s.includes('atari')) return 'rl-policy';
  if (s.includes('visual-language') || s.includes('language-image') || s.includes('multimodal') || s.includes('blip') || s.includes('flamingo') || s.includes('imagebind') || s.includes('llava') || s.includes('gemini')) return 'vlm';
  if (s.includes('contrastive-captioner') || s.includes('cogvlm')) return 'vlm';
  if (s.includes('word2vec') || s.includes('glove') || s.includes('word-representation') || s.includes('sentence-embedding')) return 'embedding';
  if (s.includes('speech-recognition') || s.includes('whisper')) return 'speech';
  if (s.includes('consistency-model') || s.includes('flow-matching') || s.includes('score-based-generative')) return 'diffusion';
  if (s.includes('dinov2') || s.includes('masked-autoencoder')) return 'vit';
  if (s.includes('dream-to-control') || s.includes('hindsight-experience')) return 'rl-policy';
  if (s.includes('electra') || s.includes('xlnet') || s.includes('longformer')) return 'bert';
  if (s.includes('inception-v1') || s.includes('mobilenet') || s.includes('squeeze-and-excitation')) return 'cnn';
  if (s.includes('neural-machine-translation')) return 'seq2seq';
  if (s.includes('ring-attention') || s.includes('roformer')) return 'transformer';
  if (s.includes('constitutional-ai') || s.includes('self-instruct') || s.includes('openai-o1')) return 'rlhf';
  if (s.includes('internet-augmented')) return 'rag';
  if (s.includes('scaling-laws') || s.includes('emerging-abilities')) return 'gpt';
  if (s.includes('adam-a-method') || s.includes('deep-double-descent') || s.includes('deep-learning-nature') || s.includes('dropout-a-simple-way') || s.includes('knowledge-distillation') || s.includes('layer-normalization') || s.includes('back-propagating-errors') || s.includes('lottery-ticket')) return 'paper-method';

  if (s.includes('attention-is-all') || s === 'transformer') return 'transformer';
  if (s.includes('residual') || s.includes('resnet')) return 'resnet';
  if (s.includes('bert')) return 'bert';
  if (s.includes('image-is-worth') || s.includes('vision-transformer') || s === 'vit') return 'vit';
  if (s.includes('llama')) return 'llama';
  if (s.includes('instructgpt') || s.includes('rlhf') || s.includes('ppo') || s.includes('human-feedback')) return 'rlhf';
  if (s.includes('gpt') || s.includes('generative-pre') || s.includes('language-models-are')) return 'gpt';
  if (s.includes('mixture-of-expert') || s.includes('moe') || s.includes('mixtral') || s.includes('switch-transformer')) return 'moe';
  if (s.includes('mamba') || s.includes('state-space') || s.includes('ssm') || s === 's4') return 'mamba';
  if (s.includes('graph-neural') || s.includes('gnn') || s.includes('gcn') || s.includes('graph-attention') || s.includes('graph-convolut')) return 'gnn';
  if (s.includes('t5') || s.includes('bart') || s.includes('text-to-text') || s.includes('encoder-decoder')) return 'encdec';
  if (s.includes('u-net') || s.includes('unet') || s.includes('segment')) return 'unet';
  if (s.includes('vae') || s.includes('variational')) return 'vae';
  if (s.includes('palm') || s.includes('lora') || s.includes('flash') || s.includes('chinchilla') || s.includes('dpo')) return 'transformer';
  if (s.includes('alexnet') || s.includes('imagenet-classification') || s.includes('vgg') || s.includes('batch-normalization') || s.includes('convolutional')) return 'cnn';
  if (s.includes('generative-adversarial') || s === 'gan' || s.includes('-gan')) return 'gan';
  if (s.includes('diffusion') || s.includes('stable-diffusion')) return 'diffusion';
  if (s.includes('clip')) return 'clip';
  if (s.includes('bahdanau') || s.includes('seq2seq') || s.includes('sequence-to-sequence')) return 'seq2seq';
  if (s.includes('lstm') || s.includes('long-short')) return 'lstm';
  if (s.includes('gru') || s.includes('gated-recurrent') || s.includes('recurrent') || s.includes('rnn')) return 'gru';
  return null;
}

/** General alias — resolve any architecture slug/name to a diagram slug. */
export const toDiagramSlug = paperToArchSlug;

/** Map a system-design slug/name to a pipeline diagram slug. */
export function systemToFlowSlug(idOrName: string): string {
  const s = idOrName.toLowerCase();
  if (s.includes('rag') || s.includes('retrieval')) return 'rag';
  if (s.includes('vector') || s.includes('search') || s.includes('embedding')) return 'vector-search';
  if (s.includes('serving') || s.includes('inference') || s.includes('llm')) return 'llm-serving';
  if (s.includes('recommend') || s.includes('feed') || s.includes('ranking')) return 'recommender';
  return 'sd-default';
}
