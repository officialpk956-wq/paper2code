export type LearningStep = { id: string; title: string; href: string; objective: string; minutes: number };
export type LearningPath = { id: string; title: string; level: string; description: string; steps: LearningStep[] };
export const PATHS: LearningPath[] = [
  {id:'foundations',title:'ML foundations',level:'Beginner',description:'Build a mathematical foundation before implementation.',steps:[
    {id:'math',title:'Explore mathematics',href:'/learn/mathematics',objective:'Experiment with vectors, derivatives and probability.',minutes:45},
    {id:'dot',title:'Implement dot product',href:'/dojo/numpy-dot-product',objective:'Pass the graded vector operation.',minutes:25},
    {id:'softmax',title:'Implement softmax',href:'/dojo/ml-softmax',objective:'Normalize logits with numerical stability.',minutes:35},
    {id:'gradient',title:'Implement gradient descent',href:'/dojo/ml-gradient-descent',objective:'Apply a gradient update and pass tests.',minutes:40},
  ]},
  {id:'transformers',title:'Transformer engineering',level:'Intermediate',description:'Understand attention and reproduce its core operations.',steps:[
    {id:'math',title:'Review tensor mathematics',href:'/learn/mathematics',objective:'Review matrix multiplication and softmax.',minutes:30},
    {id:'paper',title:'Read Attention Is All You Need',href:'/papers/attention-is-all-you-need',objective:'Identify attention equations and assumptions.',minutes:60},
    {id:'architecture',title:'Explore Transformer architecture',href:'/architectures/transformer',objective:'Trace Q, K, V and output shapes.',minutes:45},
    {id:'attention',title:'Implement scaled attention',href:'/dojo/transformer-scaled-dot-product-attention',objective:'Pass the attention grader.',minutes:60},
    {id:'heads',title:'Implement multi-head attention',href:'/dojo/transformer-multi-head-attention',objective:'Pass the multi-head grader.',minutes:60},
    {id:'capstone',title:'Complete attention capstone',href:'/learn#capstones-heading',objective:'Record evaluation and reproducibility evidence.',minutes:240},
  ]},
  {id:'vision',title:'Computer vision research',level:'Intermediate',description:'Study residual networks and test skip connections.',steps:[
    {id:'math',title:'Review gradient mathematics',href:'/learn/mathematics',objective:'Explore derivatives and gradient descent.',minutes:30},
    {id:'paper',title:'Read Deep Residual Learning',href:'/papers/deep-residual-learning-for-image-recognition',objective:'Explain identity and projection shortcuts.',minutes:60},
    {id:'architecture',title:'Explore ResNet',href:'/architectures/resnet',objective:'Trace the residual block and tensor shapes.',minutes:45},
    {id:'block',title:'Implement residual block',href:'/dojo/resnet-residual-block',objective:'Pass the residual block grader.',minutes:60},
    {id:'capstone',title:'Complete residual capstone',href:'/learn#capstones-heading',objective:'Compare outputs with and without a skip connection.',minutes:240},
  ]},
  {id:'llm',title:'Language model internals',level:'Advanced',description:'Reproduce causal masking and token loss.',steps:[
    {id:'paper',title:'Read GPT-3',href:'/papers/language-models-are-few-shot-learners-gpt-3',objective:'Explain the autoregressive training objective.',minutes:60},
    {id:'math',title:'Review softmax and cross-entropy',href:'/learn/mathematics',objective:'Compute target probability and loss.',minutes:35},
    {id:'causal',title:'Implement causal attention',href:'/dojo/gpt3-causal-self-attention',objective:'Pass the masking grader.',minutes:60},
    {id:'loss',title:'Implement token loss',href:'/dojo/gpt3-softmax-cross-entropy',objective:'Pass the cross-entropy grader.',minutes:45},
    {id:'capstone',title:'Complete causal LM capstone',href:'/learn#capstones-heading',objective:'Document causal invariance and limitations.',minutes:300},
  ]},
];
export type ProgressRow = {entity_id:string;status:string};
export const stepKey = (path: LearningPath, step: LearningStep) => path.id+':'+step.id;
export function completedSteps(rows: ProgressRow[]) {
  const known = new Set(PATHS.flatMap(p=>p.steps.map(s=>stepKey(p,s))));
  return new Set(rows.filter(r=>r.status==='completed' && known.has(r.entity_id)).map(r=>r.entity_id));
}
export function nextStep(path: LearningPath, completed: Set<string>) {
  return path.steps.find(s=>!completed.has(stepKey(path,s)));
}
