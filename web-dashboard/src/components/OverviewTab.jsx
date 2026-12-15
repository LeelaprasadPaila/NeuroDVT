import React from 'react';
import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { CheckCircle2, Cpu, Database, Layers, Info } from 'lucide-react';

const OverviewTab = ({ modelInfo, metrics, ablation, apiOnline }) => {
  const convergence = metrics?.convergence || [];
  const benchmarks = modelInfo?.reference_benchmarks || [];
  const params = modelInfo?.parameters || { backbone_params: 0, classifier_params: 0, total_params: 0 };

  const kpis = [
    {
      label: 'Reference CIFAR-10 Acc.',
      value: '91.5%',
      subtext: 'DVT-LSA benchmark (100 epochs)',
      icon: CheckCircle2,
    },
    {
      label: 'Classifier Head Saving',
      value: `${ablation?.classifier_param_reduction_pct ?? 41.73}%`,
      subtext: `${params.classifier_params.toLocaleString()} vs ${(ablation?.vit_mlp?.classifier_params ?? 71178).toLocaleString()} params`,
      icon: Layers,
    },
    {
      label: 'Model Parameters',
      value: `${(params.total_params / 1_000_000).toFixed(2)}M`,
      subtext: `${modelInfo?.config?.depth ?? 6} LSA blocks · ${modelInfo?.config?.num_branches ?? 16} branches`,
      icon: Cpu,
    },
    {
      label: 'Supported Datasets',
      value: '3 Benchmarks',
      subtext: 'CIFAR-10, CIFAR-100, SVHN',
      icon: Database,
    },
  ];

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {kpis.map((item) => (
          <div key={item.label} className="research-card p-5">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">{item.label}</p>
                <p className="text-2xl font-semibold text-slate-900 mt-1.5 font-mono">{item.value}</p>
                <p className="text-xs text-slate-500 mt-1">{item.subtext}</p>
              </div>
              <div className="p-2 bg-slate-100 text-blue-800 rounded-md">
                <item.icon size={18} />
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="research-card p-6 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-5">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Training & Validation Convergence</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Validation accuracy (%) and training loss across 100-epoch CosineAnnealingLR schedule
              </p>
            </div>
            <span className="badge-neutral">
              {metrics?.is_reference_sample ? 'Reference Report Data' : 'Live Checkpoint Logs'}
            </span>
          </div>

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={convergence} margin={{ top: 5, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="epoch" stroke="#64748b" fontSize={12} tickLine={false} />
                <YAxis stroke="#64748b" fontSize={12} tickLine={false} domain={[0, 100]} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    border: '1px solid #cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#0f172a',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="val_acc"
                  name="Validation Accuracy (%)"
                  stroke="#1e3a8a"
                  fill="#dbeafe"
                  fillOpacity={0.6}
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="research-card p-6">
          <div className="mb-5">
            <h3 className="text-base font-semibold text-slate-900">Reference Accuracy Comparison</h3>
            <p className="text-xs text-slate-500 mt-0.5">CIFAR-10 published benchmark comparison (%)</p>
          </div>

          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={benchmarks} layout="vertical" margin={{ top: 0, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis type="number" domain={[80, 100]} stroke="#64748b" fontSize={11} tickLine={false} unit="%" />
                <YAxis
                  dataKey="model"
                  type="category"
                  stroke="#475569"
                  fontSize={11}
                  width={118}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    border: '1px solid #cbd5e1',
                    borderRadius: '6px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="cifar10_acc" name="CIFAR-10 Accuracy (%)" fill="#0f766e" radius={[0, 4, 4, 0]} barSize={20} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 text-xs text-slate-500 flex items-start gap-2">
            <Info size={14} className="shrink-0 mt-0.5 text-slate-400" />
            <span>
              Reference benchmarks compare full-scale models from the project report. Inspect the Ablation tab for exact
              parameter counts of this PyTorch implementation.
            </span>
          </div>
        </div>
      </div>

      {/* Benchmark Table + Architecture Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="research-card p-6 lg:col-span-2 overflow-x-auto">
          <h3 className="text-base font-semibold text-slate-900 mb-4">Comparative Architecture Summary</h3>
          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <th className="py-2.5 pr-4 font-semibold">Model</th>
                <th className="py-2.5 px-4 font-semibold">Classifier Head</th>
                <th className="py-2.5 px-4 font-semibold text-right">Parameters</th>
                <th className="py-2.5 pl-4 font-semibold text-right">CIFAR-10 Acc.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {benchmarks.map((row) => (
                <tr key={row.model} className="hover:bg-slate-50/70">
                  <td className="py-3 pr-4 font-medium text-slate-900">{row.model}</td>
                  <td className="py-3 px-4 text-slate-600">{row.classifier_type}</td>
                  <td className="py-3 px-4 text-right font-mono text-slate-700">{row.params_millions}M</td>
                  <td className="py-3 pl-4 text-right font-mono font-semibold text-blue-900">{row.cifar10_acc}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="research-card p-6 space-y-4">
          <h3 className="text-base font-semibold text-slate-900">System Runtime Summary</h3>
          <dl className="space-y-2.5 text-sm">
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <dt className="text-slate-500">API Connection</dt>
              <dd className="font-medium text-slate-900">{apiOnline ? 'Connected (Live)' : 'Offline (Demo)'}</dd>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <dt className="text-slate-500">Trained Checkpoint</dt>
              <dd className="font-medium text-slate-900">{modelInfo?.weights_loaded ? 'Loaded' : 'Not Attached'}</dd>
            </div>
            <div className="flex justify-between py-1.5 border-b border-slate-100">
              <dt className="text-slate-500">Backbone Params</dt>
              <dd className="font-mono text-slate-800">{params.backbone_params.toLocaleString()}</dd>
            </div>
            <div className="flex justify-between py-1.5">
              <dt className="text-slate-500">Dendritic Head Params</dt>
              <dd className="font-mono text-slate-800">{params.classifier_params.toLocaleString()}</dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
};

export default OverviewTab;
