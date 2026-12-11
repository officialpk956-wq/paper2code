export type LabId = 'linear' | 'calculus' | 'probability' | 'optimization' | 'tensor' | 'softmax';

export const dot = (a: number, b: number) => a * 2 + b * 3;
export const derivative = (x: number) => 2 * x;
export const bernoulli = (p: number) => ({ mean: p, variance: p * (1 - p) });
export const gradientStep = (x: number, rate: number) => x - rate * 2 * x;
export const tensorMultiply = (a: number, b: number) => [a * 2 + b, a + b * 2];
export function softmax(values: number[]) {
  if (!values.length || values.some(v => !Number.isFinite(v))) throw new RangeError('Expected finite logits');
  const max = Math.max(...values);
  const exp = values.map(v => Math.exp(v - max));
  const total = exp.reduce((a, b) => a + b, 0);
  return exp.map(v => v / total);
}
export function gradientTrace(x: number, rate: number, steps = 6) {
  return Array.from({ length: steps + 1 }, (_, i) => {
    if (i) x = gradientStep(x, rate);
    return x;
  });
}
export const LABS = [
  { id: 'linear', title: 'Linear algebra', description: 'Dot products measure alignment; each component contributes to the output.', labels: ['Vector x₁', 'Vector x₂'], defaults: [1, 2], ranges: [[-5, 5, 1], [-5, 5, 1]], formula: 'x · w = 2x₁ + 3x₂', problem: 'numpy-dot-product', numpy: 'np.dot([a, b], [2, 3])', torch: 'torch.dot(torch.tensor([a, b], dtype=torch.float32), torch.tensor([2., 3.]))' },
  { id: 'calculus', title: 'Calculus & autodiff', description: 'The derivative is the slope of the tangent to a quadratic.', labels: ['Input x'], defaults: [2], ranges: [[-5, 5, .25]], formula: 'f(x) = x²; f′(x) = 2x', problem: 'ml-gradient-descent', numpy: 'gradient = 2 * a', torch: 'x = torch.tensor(float(a), requires_grad=True)\n(x**2).backward()\nprint(x.grad)' },
  { id: 'probability', title: 'Probability & statistics', description: 'A Bernoulli variable takes 1 with probability p and 0 otherwise.', labels: ['Probability p'], defaults: [.5], ranges: [[0, 1, .05]], formula: 'E[X] = p; Var(X) = p(1 − p)', problem: 'stats-mean-var-std', numpy: 'mean, variance = a, a * (1 - a)', torch: 'dist = torch.distributions.Bernoulli(torch.tensor(float(a)))\nprint(dist.mean, dist.variance)' },
  { id: 'optimization', title: 'Loss & optimization', description: 'Gradient descent updates a parameter to minimize squared error against zero.', labels: ['Starting parameter', 'Learning rate'], defaults: [3, .2], ranges: [[-5, 5, .25], [0, 1.2, .05]], formula: 'xₜ₊₁ = xₜ − η(2xₜ)', problem: 'ml-gradient-descent', numpy: 'x = a\nfor _ in range(6): x -= b * 2 * x', torch: 'x = torch.tensor(float(a), requires_grad=True)\nopt = torch.optim.SGD([x], lr=b)\nfor _ in range(6):\n    opt.zero_grad(); (x**2).backward(); opt.step()' },
  { id: 'tensor', title: 'Tensor operations', description: 'A 1×2 input multiplied by a 2×2 weight matrix yields a 1×2 output.', labels: ['Input x₁', 'Input x₂'], defaults: [1, 2], ranges: [[-5, 5, 1], [-5, 5, 1]], formula: '[a,b] × [[2,1],[1,2]]', problem: 'numpy-array-creation', numpy: 'np.array([[a,b]]) @ np.array([[2,1],[1,2]])', torch: 'torch.tensor([[a,b]], dtype=torch.float32) @ torch.tensor([[2.,1.],[1.,2.]])' },
  { id: 'softmax', title: 'Softmax & cross-entropy', description: 'Stable softmax maps logits to probabilities; the target is class 0.', labels: ['Class 0 logit', 'Class 1 logit'], defaults: [1, 0], ranges: [[-10, 10, .25], [-10, 10, .25]], formula: 'pᵢ = exp(zᵢ − max(z)) / Σ exp(zⱼ − max(z)); L = −log(p₀)', problem: 'ml-softmax', numpy: 'z = np.array([a,b,0.]); e = np.exp(z-z.max()); p = e/e.sum()\nloss = -np.log(p[0])', torch: 'z = torch.tensor([[a,b,0.]])\np = z.softmax(dim=1)\nloss = torch.nn.functional.cross_entropy(z, torch.tensor([0]))' },
] as const;
