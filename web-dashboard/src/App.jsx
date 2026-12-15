import React, { useEffect, useState } from 'react';
import {
  LayoutDashboard,
  Cpu,
  BarChart3,
  BookOpen,
  Download,
  Menu,
  X,
  RefreshCw,
} from 'lucide-react';
import OverviewTab from './components/OverviewTab';
import InferenceTab from './components/InferenceTab';
import AblationTab from './components/AblationTab';
import MethodologyTab from './components/MethodologyTab';
import {
  DEFAULT_ABLATION,
  DEFAULT_HYPERPARAMETERS,
  DEFAULT_MODEL_INFO,
  REFERENCE_CONVERGENCE,
} from './data/referenceData';

const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '');

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview & Benchmarks', icon: LayoutDashboard },
  { id: 'inference', label: 'Inference Lab', icon: Cpu },
  { id: 'ablation', label: 'Ablation & Evaluation', icon: BarChart3 },
  { id: 'methodology', label: 'Methodology & API', icon: BookOpen },
];

const App = () => {
  const [activeTab, setActiveTab] = useState('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [apiOnline, setApiOnline] = useState(false);
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(DEFAULT_MODEL_INFO);
  const [ablation, setAblation] = useState(DEFAULT_ABLATION);
  const [metrics, setMetrics] = useState({
    source: 'reference_report_sample',
    is_reference_sample: true,
    convergence: REFERENCE_CONVERGENCE,
    evaluation: null,
    hyperparameters: DEFAULT_HYPERPARAMETERS,
  });
  const [refreshing, setRefreshing] = useState(false);

  const syncBackend = async () => {
    setRefreshing(true);
    try {
      const healthRes = await fetch(`${API_BASE_URL}/health`);
      if (!healthRes.ok) throw new Error('Health check failed');
      const healthData = await healthRes.json();
      setHealth(healthData);
      setApiOnline(true);

      const [infoRes, metricsRes, ablationRes] = await Promise.all([
        fetch(`${API_BASE_URL}/model-info`),
        fetch(`${API_BASE_URL}/metrics`),
        fetch(`${API_BASE_URL}/ablation`),
      ]);

      if (infoRes.ok) setModelInfo(await infoRes.json());
      if (metricsRes.ok) setMetrics(await metricsRes.json());
      if (ablationRes.ok) setAblation(await ablationRes.json());
    } catch {
      setApiOnline(false);
      setHealth(null);
    } finally {
      setRefreshing(false);
    }
  };

  useEffect(() => {
    syncBackend();
  }, []);

  const handleExportReport = () => {
    const reportPayload = {
      project: 'NeuroDVT — Bio-Inspired Dendritic Vision Transformer',
      exported_at: new Date().toISOString(),
      api_connected: apiOnline,
      api_base_url: API_BASE_URL,
      health,
      model_info: modelInfo,
      ablation,
      metrics,
    };

    const blob = new Blob([JSON.stringify(reportPayload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'neurodvt-technical-report.json';
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const selectTab = (id) => {
    setActiveTab(id);
    setMobileMenuOpen(false);
  };

  const activeTitle = NAV_ITEMS.find((n) => n.id === activeTab)?.label || 'Dashboard';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col lg:flex-row">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-white border-r border-slate-200">
        <div className="px-6 py-5 border-b border-slate-200">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-blue-800">
            M.Tech Research System
          </p>
          <h1 className="text-lg font-bold text-slate-900 mt-0.5">NeuroDVT</h1>
          <p className="text-xs text-slate-500 mt-0.5">Dendritic Vision Transformer</p>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => selectTab(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-md text-sm font-medium transition-colors ${
                  active
                    ? 'bg-blue-50 text-blue-900 border border-blue-200'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <item.icon size={17} className={active ? 'text-blue-800' : 'text-slate-400'} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1.5">
          <p className="font-semibold text-slate-700">Reference Inspiration</p>
          <p className="leading-relaxed">
            Zhang et al., IEEE/CAA J. Autom. Sinica (2024) — Dendritic Learning-Incorporated ViT.
          </p>
        </div>
      </aside>

      {/* Mobile Header */}
      <header className="lg:hidden bg-white border-b border-slate-200 px-4 py-3 flex items-center justify-between sticky top-0 z-30">
        <div>
          <h1 className="text-base font-bold text-slate-900">NeuroDVT</h1>
          <p className="text-[11px] text-slate-500">Dendritic Vision Transformer</p>
        </div>
        <button
          type="button"
          onClick={() => setMobileMenuOpen((prev) => !prev)}
          className="p-2 rounded-md border border-slate-200 text-slate-700"
          aria-label="Toggle navigation"
        >
          {mobileMenuOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      </header>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="lg:hidden bg-white border-b border-slate-200 px-4 py-3 space-y-1">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => selectTab(item.id)}
              className={`w-full flex items-center gap-3 px-3 py-2 rounded-md text-sm font-medium ${
                activeTab === item.id ? 'bg-blue-50 text-blue-900' : 'text-slate-700 hover:bg-slate-100'
              }`}
            >
              <item.icon size={16} />
              <span>{item.label}</span>
            </button>
          ))}
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        <header className="bg-white border-b border-slate-200 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-semibold text-slate-900">{activeTitle}</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              ViT-LSA Feature Extractor + Bio-Inspired Synapse-Dendrite-Soma Classifier
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <span className={apiOnline ? 'badge-success' : 'badge-warning'}>
              <span
                className={`w-2 h-2 rounded-full ${apiOnline ? 'bg-emerald-600' : 'bg-amber-600'}`}
              />
              {apiOnline
                ? health?.weights_loaded
                  ? 'API Online · Weights Loaded'
                  : 'API Online · Untrained Demo'
                : 'API Offline · Reference Mode'}
            </span>

            <button
              type="button"
              onClick={syncBackend}
              disabled={refreshing}
              className="btn-secondary"
              title="Re-check FastAPI backend status"
            >
              <RefreshCw size={14} className={refreshing ? 'animate-spin' : ''} />
              <span className="hidden sm:inline">Refresh</span>
            </button>

            <button type="button" onClick={handleExportReport} className="btn-primary">
              <Download size={14} />
              <span>Export Report</span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-7xl w-full mx-auto">
          {activeTab === 'overview' && (
            <OverviewTab
              modelInfo={modelInfo}
              metrics={metrics}
              ablation={ablation}
              apiOnline={apiOnline}
            />
          )}
          {activeTab === 'inference' && (
            <InferenceTab
              apiBaseUrl={API_BASE_URL}
              apiOnline={apiOnline}
              weightsLoaded={Boolean(health?.weights_loaded)}
            />
          )}
          {activeTab === 'ablation' && <AblationTab ablation={ablation} metrics={metrics} />}
          {activeTab === 'methodology' && (
            <MethodologyTab apiBaseUrl={API_BASE_URL} apiOnline={apiOnline} />
          )}
        </main>
      </div>
    </div>
  );
};

export default App;
