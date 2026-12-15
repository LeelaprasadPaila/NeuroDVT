import React from 'react';

const MethodologyTab = ({ apiBaseUrl, apiOnline }) => {
  const stages = [
    {
      step: '01',
      title: 'Patch Partitioning & Positional Encoding',
      desc: 'Input RGB images (32×32) are divided into non-overlapping 4×4 patches (64 tokens), linearly projected to 128-dim embeddings, prepended with a learnable [CLS] token, and summed with positional embeddings.',
    },
    {
      step: '02',
      title: 'Locality Self-Attention (LSA) Backbone',
      desc: 'Six Transformer encoder blocks compute self-attention with diagonal self-masking (m = J_n − ∞I_n) and a learnable scaling factor γ, reducing attention smoothing on small-scale image datasets.',
    },
    {
      step: '03',
      title: 'Homeostatic Feature Normalization η(x)',
      desc: 'Both input features and synaptic outputs pass through learnable per-dimension standardization (θ, λ), mimicking biological synaptic scaling before nonlinear activation.',
    },
    {
      step: '04',
      title: 'Synapse-Dendrite-Soma Classification',
      desc: 'Each class evaluates 16 parallel dendritic branches via elementwise synaptic weights, sigmoid gating δ(·), and hierarchical summation in the soma layer to produce final class logits.',
    },
  ];

  const endpoints = [
    { method: 'GET', path: '/health', purpose: 'Service health, device type, PyTorch version, and weights status' },
    { method: 'GET', path: '/model-info', purpose: 'DVT configuration, CIFAR-10 classes, and exact parameter breakdown' },
    { method: 'GET', path: '/metrics', purpose: 'Training/validation convergence logs and evaluation summary' },
    { method: 'GET', path: '/ablation', purpose: 'Live PyTorch comparison of Dendritic vs. MLP-512 heads and branch scaling' },
    { method: 'POST', path: '/predict', purpose: 'Multipart image classification with probabilities and dendritic branch activations' },
  ];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="research-card p-6 space-y-3">
          <h3 className="text-base font-semibold text-slate-900">Locality Self-Attention (LSA)</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Standard dot-product attention often distributes excessive weight to a token&apos;s own representation on
            low-resolution datasets. Masking the attention matrix diagonal forces each patch to attend to neighboring
            spatial context while tuning sharpness via a learnable temperature.
          </p>
          <div className="p-3.5 rounded bg-slate-900 text-slate-100 font-mono text-xs overflow-x-auto">
            z = softmax(m ⊙ (Q · Kᵀ / √γ)) · V, where m = Jₙ − ∞Iₙ
          </div>
        </div>

        <div className="research-card p-6 space-y-3">
          <h3 className="text-base font-semibold text-slate-900">Dendritic Network Formulation</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Replacing a dense MLP classifier with parallel dendritic branches captures nonlinear feature interactions
            with structured sparsity. Normalization η(x) stabilizes branch responses prior to somatic summation.
          </p>
          <div className="p-3.5 rounded bg-slate-900 text-slate-100 font-mono text-xs overflow-x-auto space-y-1">
            <p>yₖ = Σᵢ Σⱼ δ(η(wₖᵢⱼ · η(x)ⱼ + bₖᵢⱼ))</p>
            <p>η(x) = ((x − μ) / √(σ² + ε)) · θ + λ</p>
          </div>
        </div>
      </div>

      <div className="research-card p-6">
        <h3 className="text-base font-semibold text-slate-900 mb-5">Four-Stage Processing Pipeline</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {stages.map((item) => (
            <div key={item.step} className="p-4 rounded-lg border border-slate-200 bg-slate-50/70 flex gap-4">
              <span className="font-mono text-lg font-semibold text-blue-800 shrink-0">{item.step}</span>
              <div>
                <h4 className="text-sm font-semibold text-slate-900">{item.title}</h4>
                <p className="text-xs text-slate-600 mt-1 leading-relaxed">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="research-card p-6 overflow-x-auto">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="text-base font-semibold text-slate-900">FastAPI Inference & Telemetry Endpoints</h3>
            <p className="text-xs text-slate-500 mt-0.5 font-mono">Base URL: {apiBaseUrl}</p>
          </div>
          <span className={apiOnline ? 'badge-success' : 'badge-neutral'}>
            {apiOnline ? 'API Reachable' : 'API Not Connected'}
          </span>
        </div>

        <table className="w-full text-sm text-left border-collapse">
          <thead>
            <tr className="border-b border-slate-200 text-xs uppercase text-slate-500">
              <th className="py-2 pr-4 font-semibold">Method</th>
              <th className="py-2 px-4 font-semibold">Endpoint</th>
              <th className="py-2 pl-4 font-semibold">Description</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {endpoints.map((ep) => (
              <tr key={ep.path}>
                <td className="py-2.5 pr-4 font-mono text-xs font-semibold text-blue-800">{ep.method}</td>
                <td className="py-2.5 px-4 font-mono text-xs text-slate-900">{ep.path}</td>
                <td className="py-2.5 pl-4 text-xs text-slate-600">{ep.purpose}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default MethodologyTab;
