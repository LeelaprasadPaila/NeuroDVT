import React, { useState, useEffect } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { Upload, AlertTriangle, CheckCircle2, Clock, Sparkles } from 'lucide-react';
import {
  SAMPLE_TEST_CASES,
  createSamplePngBlob,
  buildOfflineDemoPrediction,
} from '../data/referenceData';

const MAX_FILE_BYTES = 5 * 1024 * 1024;
const ACCEPTED_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp'];

const InferenceTab = ({ apiBaseUrl, apiOnline, weightsLoaded }) => {
  const [samples, setSamples] = useState([]);
  const [selectedPreview, setSelectedPreview] = useState(null);
  const [selectedName, setSelectedName] = useState('');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [result, setResult] = useState(null);
  const [latencyHistory, setLatencyHistory] = useState([]);

  useEffect(() => {
    let active = true;
    Promise.all(
      SAMPLE_TEST_CASES.map(async (sample) => {
        const { blob, dataUrl } = await createSamplePngBlob(sample);
        return { ...sample, blob, dataUrl };
      })
    ).then((built) => {
      if (active) setSamples(built);
    });
    return () => {
      active = false;
    };
  }, []);

  const runInference = async (fileBlob, fileName, previewUrl, fallbackHint = 'Airplane') => {
    setErrorMsg('');
    setSelectedPreview(previewUrl);
    setSelectedName(fileName);
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append('file', fileBlob, fileName);

      const response = await fetch(`${apiBaseUrl}/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errPayload = await response.json().catch(() => ({}));
        throw new Error(errPayload.detail || `Server responded with status ${response.status}`);
      }

      const data = await response.json();
      setResult({ ...data, is_offline_demo: false });
      if (typeof data.latency_ms === 'number') {
        setLatencyHistory((prev) => [
          ...prev.slice(-7),
          { trial: `#${prev.length + 1}`, latency_ms: data.latency_ms, label: data.class },
        ]);
      }
    } catch (err) {
      if (!apiOnline) {
        const demoResult = buildOfflineDemoPrediction(fallbackHint);
        setResult(demoResult);
        setErrorMsg(
          'Backend API is offline; showing deterministic client-side demo output. Start FastAPI or connect Render API for live PyTorch inference.'
        );
      } else {
        setErrorMsg(err.message || 'Inference request failed.');
        setResult(null);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setErrorMsg('Unsupported file format. Please upload a JPG, PNG, WEBP, or BMP image.');
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setErrorMsg('File exceeds the 5 MB upload limit.');
      return;
    }

    const previewUrl = URL.createObjectURL(file);
    runInference(file, file.name, previewUrl);
  };

  const branchData = (result?.dendritic_branch_activations || []).map((val, idx) => ({
    branch: `B${idx + 1}`,
    activation: val,
  }));

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Upload & Sample Selector */}
        <div className="research-card p-6 lg:col-span-5 space-y-5">
          <div>
            <h3 className="text-base font-semibold text-slate-900">Image Input</h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Images are resized to 32×32 and normalized using CIFAR-10 channel statistics.
            </p>
          </div>

          <label className="block border-2 border-dashed border-slate-300 hover:border-blue-700 rounded-lg p-8 text-center cursor-pointer bg-slate-50/70 transition-colors">
            <Upload className="mx-auto text-slate-400 mb-3" size={28} />
            <span className="block text-sm font-medium text-slate-800">Select or drop an image file</span>
            <span className="block text-xs text-slate-500 mt-1">JPG, PNG, WEBP, BMP · Max 5 MB</span>
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp,image/bmp"
              className="hidden"
              onChange={handleFileChange}
            />
          </label>

          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2.5">
              Quick Sample Test Images
            </p>
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-2 gap-2.5">
              {samples.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() =>
                    runInference(sample.blob, `${sample.id}.png`, sample.dataUrl, sample.label)
                  }
                  className="flex items-center gap-2.5 p-2 rounded-md border border-slate-200 hover:border-blue-700 hover:bg-slate-50 text-left transition-colors"
                >
                  <img
                    src={sample.dataUrl}
                    alt={sample.label}
                    className="w-8 h-8 rounded border border-slate-200 shrink-0"
                  />
                  <span className="text-xs font-medium text-slate-700 truncate">{sample.label}</span>
                </button>
              ))}
            </div>
          </div>

          {errorMsg && (
            <div className="p-3 rounded-md bg-amber-50 border border-amber-200 text-xs text-amber-900 flex items-start gap-2">
              <AlertTriangle size={15} className="shrink-0 mt-0.5 text-amber-700" />
              <span>{errorMsg}</span>
            </div>
          )}
        </div>

        {/* Prediction Results */}
        <div className="research-card p-6 lg:col-span-7 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Classification Output</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Top prediction, out-of-distribution check, and 10-class softmax distribution
              </p>
            </div>
            {result && (
              <span className={result.is_offline_demo ? 'badge-warning' : 'badge-success'}>
                {result.is_offline_demo
                  ? 'Offline Demo Simulation'
                  : weightsLoaded
                  ? 'Live PyTorch (Trained Weights)'
                  : 'Live PyTorch (Untrained Demo)'}
              </span>
            )}
          </div>

          {!selectedPreview && (
            <div className="border border-slate-200 rounded-lg bg-slate-50 p-10 text-center text-sm text-slate-500">
              Upload an image or choose one of the sample inputs on the left to inspect DVT classification and
              dendritic branch activations.
            </div>
          )}

          {selectedPreview && (
            <div className="space-y-6">
              <div className="flex flex-col sm:flex-row gap-5 items-start sm:items-center p-4 bg-slate-50 border border-slate-200 rounded-lg">
                <img
                  src={selectedPreview}
                  alt={selectedName}
                  className="w-24 h-24 rounded-md object-cover border border-slate-300 bg-white shrink-0"
                />
                <div className="flex-1 min-w-0">
                  <p className="text-xs text-slate-500 font-mono truncate">{selectedName}</p>
                  {loading ? (
                    <p className="text-sm font-medium text-blue-800 mt-2">
                      Running ViT-LSA feature extraction & Dendritic Soma aggregation...
                    </p>
                  ) : result ? (
                    <div className="mt-1.5 space-y-2">
                      <div className="flex flex-wrap items-baseline gap-3">
                        <span className="text-2xl font-semibold text-slate-900">
                          {result.is_uncertain ? 'Uncertain Sample' : result.class}
                        </span>
                        <span className="font-mono text-sm font-semibold text-blue-800">
                          {result.confidence.toFixed(2)}% confidence
                        </span>
                        {result.latency_ms !== null && (
                          <span className="inline-flex items-center gap-1 text-xs text-slate-500 font-mono">
                            <Clock size={12} /> {result.latency_ms} ms
                          </span>
                        )}
                      </div>

                      {result.is_uncertain && (
                        <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-2.5 py-1.5">
                          Confidence is below 50%. Input may be out-of-distribution relative to CIFAR-10 (top logit:{' '}
                          <strong>{result.class}</strong>).
                        </p>
                      )}

                      {!result.is_uncertain && !result.is_offline_demo && !weightsLoaded && (
                        <p className="text-xs text-slate-600">
                          <CheckCircle2 size={12} className="inline mr-1 text-slate-500" />
                          API executed live PyTorch inference using un-finetuned initialization (no{' '}
                          <code>best_model.pth</code> checkpoint attached on server).
                        </p>
                      )}
                    </div>
                  ) : null}
                </div>
              </div>

              {result && !loading && (
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">
                      Class Probability Distribution (%)
                    </h4>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={result.probabilities}
                          layout="vertical"
                          margin={{ top: 0, right: 16, left: 0, bottom: 0 }}
                        >
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                          <XAxis type="number" domain={[0, 100]} stroke="#64748b" fontSize={11} unit="%" />
                          <YAxis
                            dataKey="class"
                            type="category"
                            stroke="#475569"
                            fontSize={11}
                            width={82}
                            interval={0}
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
                          <Bar dataKey="probability" name="Probability (%)" fill="#1e3a8a" radius={[0, 3, 3, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3 flex items-center gap-1.5">
                      <Sparkles size={13} className="text-teal-700" />
                      Dendritic Branch Soma Energy (16 Branches)
                    </h4>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={branchData} margin={{ top: 5, right: 10, left: -18, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                          <XAxis dataKey="branch" stroke="#64748b" fontSize={10} tickLine={false} />
                          <YAxis stroke="#64748b" fontSize={11} tickLine={false} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: '#ffffff',
                              border: '1px solid #cbd5e1',
                              borderRadius: '6px',
                              fontSize: '12px',
                            }}
                          />
                          <Bar dataKey="activation" name="Branch Sum" fill="#0f766e" radius={[3, 3, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Measured Session Latency Log */}
      <div className="research-card p-6">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold text-slate-900">Measured Inference Latency (Current Session)</h3>
          <span className="text-xs text-slate-500 font-mono">{latencyHistory.length} live API calls</span>
        </div>
        {latencyHistory.length === 0 ? (
          <p className="text-xs text-slate-500">
            No live backend inference requests recorded in this browser session yet.
          </p>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-8 gap-3">
            {latencyHistory.map((item) => (
              <div key={item.trial} className="p-2.5 rounded border border-slate-200 bg-slate-50 text-center">
                <p className="text-[11px] text-slate-500 font-mono">{item.trial}</p>
                <p className="text-sm font-semibold text-slate-900 font-mono mt-0.5">{item.latency_ms} ms</p>
                <p className="text-[11px] text-slate-600 truncate">{item.label}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default InferenceTab;
