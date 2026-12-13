export type Milestone = { id: string; title: string; task: string; evidence: string; href: string; link: string };
export type Capstone = { id: string; title: string; question: string; hours: string; milestones: Milestone[] };

export const CAPSTONES: Capstone[] = [
  {
    id: 'transformer', title: 'Reproduce scaled attention', hours: '4–6 hours',
    question: 'How do scaling and masking affect the output of self-attention?',
    milestones: [
      {id:'read',title:'Read the research',task:'Summarize section 3.2 and identify Q, K, V and the scaling factor.',evidence:'Record the equation and paper section.',href:'/papers/attention-is-all-you-need',link:'Read paper'},
      {id:'math',title:'Establish the mathematics',task:'Work through softmax on a small vector; compare scaled and unscaled logits.',evidence:'Record input logits, scale, and both probability vectors.',href:'/learn/mathematics',link:'Mathematics lab'},
      {id:'build',title:'Implement attention',task:'Implement the scaled dot-product attention function and pass its grader.',evidence:'Record submission identifier and test result.',href:'/dojo/transformer-scaled-dot-product-attention',link:'Open coding challenge'},
      {id:'evaluate',title:'Evaluate and ablate',task:'Test a fixed synthetic input with and without a mask and verify row normalization and blocked positions.',evidence:'Record input shapes, observed results, and expected results.',href:'/dojo/transformer-multi-head-attention',link:'Extend to multiple heads'},
      {id:'report',title:'Write the reproducibility report',task:'Summarize method, test results, ablation, limitations, and how to reproduce.',evidence:'Write a short report including the exact seed or fixed inputs.',href:'/papers/attention-is-all-you-need',link:'Review source'},
    ],
  },
  {
    id:'resnet',title:'Investigate residual connections',hours:'4–6 hours',
    question:'What changes when an identity skip connection is added to a residual block?',
    milestones:[
      {id:'read',title:'Read the research',task:'Explain the residual formulation and distinguish identity from projection shortcuts.',evidence:'Record equation and section reference.',href:'/papers/deep-residual-learning-for-image-recognition',link:'Read paper'},
      {id:'math',title:'Establish the mathematics',task:'Derive the gradient of y=x+F(x) for F(x)=ax and compare with y=F(x).',evidence:'Record both derivatives for a=0.5.',href:'/learn/mathematics',link:'Mathematics lab'},
      {id:'build',title:'Implement a residual block',task:'Complete the graded residual block implementation.',evidence:'Record submission identifier and test result.',href:'/dojo/resnet-residual-block',link:'Open coding challenge'},
      {id:'evaluate',title:'Evaluate and ablate',task:'Compare shape-preserving outputs of the same fixed input with and without a skip connection. Include a zero residual test.',evidence:'Record inputs, outputs and shape checks.',href:'/architectures/resnet',link:'Inspect architecture'},
      {id:'report',title:'Write the reproducibility report',task:'Report the observed effect of the skip connection and distinguish it from claims about full-network training.',evidence:'Record method, results and limitations.',href:'/papers/deep-residual-learning-for-image-recognition',link:'Review source'},
    ],
  },
  {
    id:'gpt',title:'Build causal language-model primitives',hours:'5–7 hours',
    question:'How does causal masking prevent future-token leakage and how is token loss computed?',
    milestones:[
      {id:'read',title:'Read the research',task:'Identify the autoregressive objective and causal attention in the GPT-3 paper.',evidence:'Record the section and a concise explanation.',href:'/papers/language-models-are-few-shot-learners-gpt-3',link:'Read paper'},
      {id:'math',title:'Establish the mathematics',task:'Compute softmax and target cross-entropy for a small logits vector.',evidence:'Record logits, target index, probabilities and loss.',href:'/learn/mathematics',link:'Mathematics lab'},
      {id:'build',title:'Implement causal attention',task:'Complete the causal self-attention coding challenge and inspect grader results.',evidence:'Record submission identifier and test result.',href:'/dojo/gpt3-causal-self-attention',link:'Open coding challenge'},
      {id:'evaluate',title:'Evaluate and ablate',task:'Complete token cross-entropy; change a future token and verify an earlier output is unchanged for fixed weights.',evidence:'Record loss and causal invariance checks.',href:'/dojo/gpt3-softmax-cross-entropy',link:'Open evaluation challenge'},
      {id:'report',title:'Write the reproducibility report',task:'Document the two primitives, tests, constraints and why this is not full GPT-3 training.',evidence:'Record inputs, test outputs, and limitations.',href:'/papers/language-models-are-few-shot-learners-gpt-3',link:'Review source'},
    ],
  },
];
export type Evidence = Record<string,string>;
export function readEvidence(raw: string | null, capstone: Capstone): Evidence {
  try {
    const parsed: unknown = JSON.parse(raw || '{}');
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return Object.fromEntries(capstone.milestones.flatMap(m => {
      const value = (parsed as Record<string,unknown>)[m.id];
      return typeof value === 'string' ? [[m.id,value.slice(0,4000)]] : [];
    }));
  } catch { return {}; }
}
export function completion(capstone: Capstone, evidence: Evidence) {
  return capstone.milestones.filter(m => Boolean(evidence[m.id]?.trim())).length;
}
export function report(capstone: Capstone, evidence: Evidence) {
  return ['# '+capstone.title, capstone.question, 'Self-reported evidence; not a verified grade.', ...capstone.milestones.map(m => '## '+m.title+'\n'+(evidence[m.id]?.trim() || 'Not recorded'))].join('\n\n');
}
