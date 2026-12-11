export const STAGES = [
  {id:'ingest',label:'Data ingestion',ms:8},
  {id:'embed',label:'Embedding model',ms:25},
  {id:'index',label:'Vector index',ms:18},
  {id:'retrieve',label:'Retriever',ms:12},
  {id:'generate',label:'LLM inference',ms:180},
  {id:'monitor',label:'Monitoring',ms:5},
] as const;
export type Stage = typeof STAGES[number]['id'];
export const PRESETS: Record<string, Stage[]> = {
  RAG:['ingest','embed','index','retrieve','generate','monitor'],
  Serving:['generate','monitor'],
  Search:['ingest','embed','index','retrieve','monitor'],
};
const prerequisites: Partial<Record<Stage,Stage[]>>={embed:['ingest'],index:['embed'],retrieve:['index']};
export function evaluatePipeline(nodes: Stage[], replicas:number, requests:number) {
  const errors:string[]=[];
  if(!nodes.length) errors.push('Add at least one processing stage.');
  if(new Set(nodes).size!==nodes.length) errors.push('Stages must be unique.');
  nodes.forEach((node,i)=>{
    for(const required of prerequisites[node]??[]) if(!nodes.slice(0,i).includes(required)) errors.push(node+' requires '+required+' earlier in the pipeline.');
  });
  if(nodes.includes('generate')&&nodes.includes('retrieve')&&nodes.indexOf('retrieve')>nodes.indexOf('generate')) errors.push('Retrieval must precede generation.');
  if(!nodes.includes('monitor')) errors.push('Add monitoring for operational visibility.');
  const latency=nodes.reduce((sum,node)=>sum+(STAGES.find(s=>s.id===node)?.ms??0),0);
  const bottleneck=Math.max(0,...nodes.map(node=>STAGES.find(s=>s.id===node)?.ms??0));
  const capacity=bottleneck?1000*replicas/bottleneck:0;
  return {errors,latency,capacity,utilization:capacity?requests/capacity:0};
}
export function attention(scores:number[],temperature:number,causalPosition:number) {
  const scaled=scores.map((v,i)=>i<=causalPosition?v/temperature:-Infinity);
  const max=Math.max(...scaled);
  const exp=scaled.map(v=>Math.exp(v-max));
  const sum=exp.reduce((a,b)=>a+b,0);
  return exp.map(v=>v/sum);
}
export function kvCacheBytes(tokens:number,layers:number,heads:number,headDim:number,bytes:number) {
  return 2*tokens*layers*heads*headDim*bytes;
}
export function weightedValue(weights:number[],values:number[]) {
  return weights.reduce((sum,w,i)=>sum+w*values[i],0);
}
