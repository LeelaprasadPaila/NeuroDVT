import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { DEFAULT_HYPERPARAMETERS } from '../data/referenceData';

const AblationTab = ({ ablation, metrics }) => {
  const dvt = ablation?.dvt || { backbone_params: 0, classifier_params: 0, total_params: 0 };
  const vit = ablation?.vit_mlp || { backbone_params: 0, classifier_params: 0, total_params: 0 };
  const branchSweep = ablation?.branch_sweep || [];
  const hyperparams = metrics?.hyperparameters || DEFAULT_HYPERPARAMETERS;
  const evalData = metrics?.evaluation;

  return (
    <div className="space-y-6">
      {/* Ablation Comparison Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="research-card p-6 overflow-x-auto">
          <div className="flex items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Classifier Head Ablation Study</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Identical ViT-LSA backbone (dim=128, depth=6, heads=8) comparing Dendritic vs. MLP-512 head
              </p>
            </div>
            <span className="badge-neutral">
              {ablation?.source === 'saved_ablation_artifact'
                ? 'Saved Ablation Benchmark'
                : ablation?.source === 'live_pytorch_inspection'
                ? 'Live PyTorch Inspection'
                : 'PyTorch Architectural Spec'}
            </span>
          </div>

          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <th className="py-2.5 pr-4 font-semibold">Component</th>
                <th className="py-2.5 px-4 font-semibold text-right">DVT (Dendritic)</th>
                <th className="py-2.5 pl-4 font-semibold text-right">Standard ViT (MLP)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono text-xs sm:text-sm">
              <tr>
                <td className="py-3 pr-4 font-sans text-slate-700">ViT-LSA Backbone</td>
                <td className="py-3 px-4 text-right text-slate-900">{dvt.backbone_params.toLocaleString()}</td>
                <td className="py-3 pl-4 text-right text-slate-900">{vit.backbone_params.toLocaleString()}</td>
              </tr>
              <tr>
                <td className="py-3 pr-4 font-sans text-slate-700">Classification Head</td>
                <td className="py-3 px-4 text-right font-semibold text-teal-700">
                  {dvt.classifier_params.toLocaleString()}
                </td>
                <td className="py-3 pl-4 text-right text-slate-900">{vit.classifier_params.toLocaleString()}</td>
              </tr>
              <tr className="bg-slate-50/70">
                <td className="py-3 pr-4 font-sans font-semibold text-slate-900">Total Trainable Parameters</td>
                <td className="py-3 px-4 text-right font-semibold text-blue-900">
                  {dvt.total_params.toLocaleString()}
                </td>
                <td className="py-3 pl-4 text-right font-semibold text-slate-900">
                  {vit.total_params.toLocaleString()}
                </td>
              </tr>
            </tbody>
          </table>

          <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-500 block">Head Parameter Reduction</span>
              <span className="text-base font-semibold font-mono text-teal-700">
                {ablation?.classifier_param_reduction_pct}%
              </span>
            </div>
            <div className="p-3 rounded bg-slate-50 border border-slate-200">
              <span className="text-slate-500 block">Full-Model Reduction</span>
              <span className="text-base font-semibold font-mono text-slate-900">
                {ablation?.total_param_reduction_pct}%
              </span>
            </div>
          </div>
        </div>

        {/* Branch Sensitivity Chart */}
        <div className="research-card p-6">
          <h3 className="text-base font-semibold text-slate-900">Dendritic Branch Scaling</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Classifier head parameter count across branch configurations (K = 4, 8, 16, 32)
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={branchSweep} margin={{ top: 5, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="num_branches"
                  tickFormatter={(v) => `${v} Branches`}
                  stroke="#64748b"
                  fontSize={11}
                  tickLine={false}
                />
                <YAxis stroke="#64748b" fontSize={11} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    border: '1px solid #cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="classifier_params" name="Classifier Parameters" fill="#1e3a8a" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Hyperparameters & Evaluation Metrics */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="research-card p-6 overflow-x-auto">
          <h3 className="text-base font-semibold text-slate-900 mb-4">Training Configuration</h3>
          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <th className="py-2 pr-4 font-semibold">Hyperparameter</th>
                <th className="py-2 pl-4 font-semibold text-right">Configured Value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.entries(hyperparams).map(([key, value]) => (
                <tr key={key}>
                  <td className="py-2.5 pr-4 text-slate-600 capitalize">{key.replace(/_/g, ' ')}</td>
                  <td className="py-2.5 pl-4 text-right font-mono text-slate-900">{String(value)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="research-card p-6">
          <h3 className="text-base font-semibold text-slate-900 mb-2">Checkpoint Evaluation Report</h3>
          {evalData ? (
            <div className="space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <span className="text-[11px] text-slate-500 block">Accuracy</span>
                  <span className="font-mono font-semibold text-slate-900">{evalData.accuracy}%</span>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <span className="text-[11px] text-slate-500 block">Precision</span>
                  <span className="font-mono font-semibold text-slate-900">{evalData.precision_macro}%</span>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <span className="text-[11px] text-slate-500 block">Recall</span>
                  <span className="font-mono font-semibold text-slate-900">{evalData.recall_macro}%</span>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <span className="text-[11px] text-slate-500 block">Macro F1</span>
                  <span className="font-mono font-semibold text-slate-900">{evalData.f1_macro}%</span>
                </div>
              </div>
              <p className="text-xs text-slate-500">
                Loaded from <code>project/checkpoints/evaluation_metrics.json</code> ({evalData.dataset?.toUpperCase()}).
              </p>
            </div>
          ) : (
            <div className="text-sm text-slate-600 space-y-3 mt-3">
              <p>
                No local <code>evaluation_metrics.json</code> checkpoint report is attached to the API server yet.
              </p>
              <div className="p-3 rounded bg-slate-50 border border-slate-200 font-mono text-xs text-slate-800 space-y-1">
                <p>python project/train.py --dataset cifar10 --epochs 100</p>
                <p>python project/evaluate.py --dataset cifar10</p>
              </div>
              <p className="text-xs text-slate-500">
                Running the evaluation script generates precision, recall, macro-F1, and the confusion matrix plot
                automatically.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default AblationTab;
