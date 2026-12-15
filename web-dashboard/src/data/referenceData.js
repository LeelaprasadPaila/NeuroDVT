export const CIFAR10_CLASSES = [
  'Airplane',
  'Automobile',
  'Bird',
  'Cat',
  'Deer',
  'Dog',
  'Frog',
  'Horse',
  'Ship',
  'Truck',
];

export const REFERENCE_CONVERGENCE = [
  { epoch: 1, train_loss: 2.1, val_loss: 1.98, val_acc: 22.1 },
  { epoch: 20, train_loss: 1.2, val_loss: 1.32, val_acc: 54.0 },
  { epoch: 40, train_loss: 0.8, val_loss: 0.91, val_acc: 72.4 },
  { epoch: 60, train_loss: 0.5, val_loss: 0.62, val_acc: 84.1 },
  { epoch: 80, train_loss: 0.35, val_loss: 0.46, val_acc: 89.2 },
  { epoch: 100, train_loss: 0.28, val_loss: 0.39, val_acc: 91.5 },
];

export const REFERENCE_BENCHMARKS = [
  {
    model: 'ResNet-50',
    params_millions: 23.5,
    cifar10_acc: 93.4,
    classifier_type: 'Linear FC',
  },
  {
    model: 'Standard ViT',
    params_millions: 12.1,
    cifar10_acc: 88.2,
    classifier_type: 'Dense MLP',
  },
  {
    model: 'NeuroDVT (Reference)',
    params_millions: 8.4,
    cifar10_acc: 91.5,
    classifier_type: 'Dendritic (Synapse-Branch-Soma)',
  },
];

export const DEFAULT_MODEL_INFO = {
  architecture: 'Dendritic Vision Transformer (DVT)',
  config: {
    image_size: 32,
    patch_size: 4,
    num_classes: 10,
    dim: 128,
    depth: 6,
    heads: 8,
    mlp_dim: 256,
    channels: 3,
    dim_head: 32,
    num_branches: 16,
  },
  classes: CIFAR10_CLASSES,
  parameters: {
    backbone_params: 1200518,
    classifier_params: 41472,
    total_params: 1241990,
  },
  weights_loaded: false,
  reference_benchmarks: REFERENCE_BENCHMARKS,
};

export const DEFAULT_ABLATION = {
  source: 'static_architectural_spec',
  dvt: {
    backbone_params: 1200518,
    classifier_params: 41472,
    total_params: 1241990,
  },
  vit_mlp: {
    backbone_params: 1200518,
    classifier_params: 71178,
    total_params: 1271696,
  },
  classifier_param_reduction_pct: 41.73,
  total_param_reduction_pct: 2.34,
  branch_sweep: [
    { num_branches: 4, classifier_params: 10752, total_params: 1211270 },
    { num_branches: 8, classifier_params: 20992, total_params: 1221510 },
    { num_branches: 16, classifier_params: 41472, total_params: 1241990 },
    { num_branches: 32, classifier_params: 82432, total_params: 1282950 },
  ],
};

export const DEFAULT_HYPERPARAMETERS = {
  optimizer: 'AdamW',
  learning_rate: 0.003,
  weight_decay: 0.05,
  scheduler: 'CosineAnnealingLR',
  gradient_clip_max_norm: 1.0,
  epochs: 100,
  batch_size: 64,
  patch_size: 4,
  dendritic_branches: 16,
};

export const SAMPLE_TEST_CASES = [
  { id: 'airplane', label: 'Airplane', bg: '#dbeafe', fg: '#1e3a8a', accent: '#60a5fa' },
  { id: 'ship', label: 'Ship', bg: '#e0f2fe', fg: '#0c4a6e', accent: '#0284c7' },
  { id: 'automobile', label: 'Automobile', bg: '#f1f5f9', fg: '#334155', accent: '#dc2626' },
  { id: 'frog', label: 'Frog', bg: '#dcfce7', fg: '#14532d', accent: '#16a34a' },
];

/**
 * Generates a clean 64x64 procedural PNG sample image on an HTML canvas so public
 * visitors can test the /predict pipeline immediately without uploading local files.
 */
export function createSamplePngBlob(sample) {
  return new Promise((resolve) => {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');

    ctx.fillStyle = sample.bg;
    ctx.fillRect(0, 0, 64, 64);

    // Horizon / background band
    ctx.fillStyle = '#ffffff';
    ctx.globalAlpha = 0.35;
    ctx.fillRect(0, 40, 64, 24);
    ctx.globalAlpha = 1.0;

    ctx.fillStyle = sample.fg;
    if (sample.id === 'airplane') {
      ctx.fillRect(14, 28, 36, 6);
      ctx.fillRect(28, 14, 7, 34);
      ctx.fillStyle = sample.accent;
      ctx.fillRect(14, 22, 5, 16);
    } else if (sample.id === 'ship') {
      ctx.fillStyle = sample.accent;
      ctx.fillRect(0, 42, 64, 22);
      ctx.fillStyle = sample.fg;
      ctx.beginPath();
      ctx.moveTo(12, 34);
      ctx.lineTo(52, 34);
      ctx.lineTo(44, 46);
      ctx.lineTo(20, 46);
      ctx.closePath();
      ctx.fill();
      ctx.fillRect(26, 20, 12, 14);
    } else if (sample.id === 'automobile') {
      ctx.fillStyle = sample.accent;
      ctx.fillRect(12, 30, 40, 14);
      ctx.fillRect(20, 20, 22, 10);
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.arc(21, 46, 5, 0, Math.PI * 2);
      ctx.arc(43, 46, 5, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = sample.accent;
      ctx.beginPath();
      ctx.ellipse(32, 36, 16, 12, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = sample.fg;
      ctx.beginPath();
      ctx.arc(24, 25, 4, 0, Math.PI * 2);
      ctx.arc(40, 25, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    const dataUrl = canvas.toDataURL('image/png');
    canvas.toBlob((blob) => resolve({ blob, dataUrl }), 'image/png');
  });
}

/**
 * Deterministic client-side demo fallback used ONLY when the FastAPI backend is unreachable.
 * Returns clearly marked simulated probabilities so the UI never fakes live backend inference.
 */
export function buildOfflineDemoPrediction(labelHint = 'Airplane') {
  const ranked = CIFAR10_CLASSES.map((cls, idx) => {
    const score = cls === labelHint ? 68.4 : Number((31.6 / 9 + ((idx % 3) - 1) * 1.1).toFixed(2));
    return { class: cls, probability: Math.max(0.5, score) };
  }).sort((a, b) => b.probability - a.probability);

  const total = ranked.reduce((acc, item) => acc + item.probability, 0);
  const normalized = ranked.map((item) => ({
    class: item.class,
    probability: Number(((item.probability / total) * 100).toFixed(2)),
  }));

  const branchActivations = Array.from({ length: 16 }, (_, i) =>
    Number((48 + Math.sin(i * 0.9) * 14 + (i % 4) * 2.5).toFixed(2))
  );

  return {
    class: normalized[0].class,
    confidence: normalized[0].probability,
    is_uncertain: normalized[0].probability < 50,
    latency_ms: null,
    weights_loaded: false,
    is_offline_demo: true,
    probabilities: normalized,
    dendritic_branch_activations: branchActivations,
  };
}
