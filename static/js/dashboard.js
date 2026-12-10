/* ============================================
   Network Attack Progression Classification
   Dashboard JavaScript
   SIH26153 | INT395
   ============================================ */

// ── Plotly Dark Theme ───────────────────────
const darkLayout = {
    plot_bgcolor: '#0a0e27',
    paper_bgcolor: '#1a1f3a',
    font: { color: '#a0aec0', family: 'Inter, sans-serif', size: 12 },
    xaxis: { gridcolor: 'rgba(255,255,255,0.06)', zerolinecolor: 'rgba(255,255,255,0.1)', tickfont: { color: '#a0aec0' } },
    yaxis: { gridcolor: 'rgba(255,255,255,0.06)', zerolinecolor: 'rgba(255,255,255,0.1)', tickfont: { color: '#a0aec0' } },
    margin: { l: 60, r: 30, t: 50, b: 60 },
    colorway: ['#00d4ff','#667eea','#00ff88','#ff4444','#ffaa00','#ff8800','#a855f7','#ec4899','#06b6d4','#8b5cf6'],
    legend: { font: { color: '#a0aec0' }, bgcolor: 'rgba(0,0,0,0)' },
};

const plotConfig = { responsive: true, displayModeBar: true, displaylogo: false };

// ── Utility Functions ───────────────────────

async function apiCall(url, method = 'GET', data = null) {
    try {
        const options = { method, headers: {} };
        if (data && method !== 'GET') {
            options.headers['Content-Type'] = 'application/json';
            options.body = JSON.stringify(data);
        }
        const response = await fetch(url, options);
        const json = await response.json();
        if (!response.ok) {
            throw new Error(json.error || `HTTP ${response.status}`);
        }
        return json;
    } catch (err) {
        if (err.message && !err.message.startsWith('HTTP')) {
            showToast(err.message, 'error');
        }
        throw err;
    }
}

function showLoading(elementId) {
    const el = document.getElementById(elementId);
    if (!el) return;
    el.setAttribute('data-prev', el.innerHTML);
    el.innerHTML = '<div class="text-center py-4"><div class="spinner"></div><p class="mt-2 text-muted-custom">Processing...</p></div>';
}

function hideLoading(elementId) {
    const el = document.getElementById(elementId);
    if (!el) return;
    const prev = el.getAttribute('data-prev');
    if (prev && el.querySelector('.spinner')) {
        el.innerHTML = prev;
    }
}

function showToast(message, type = 'info') {
    let container = document.querySelector('.toast-container');
    if (!container) {
        container = document.createElement('div');
        container.className = 'toast-container';
        document.body.appendChild(container);
    }
    const icons = { success: 'fa-check-circle', error: 'fa-exclamation-circle', warning: 'fa-exclamation-triangle', info: 'fa-info-circle' };
    const toast = document.createElement('div');
    toast.className = `toast-custom ${type}`;
    toast.innerHTML = `<i class="fas ${icons[type] || icons.info}"></i><p>${message}</p>`;
    container.appendChild(toast);
    setTimeout(() => { toast.style.opacity = '0'; setTimeout(() => toast.remove(), 300); }, 5000);
}

function formatNumber(num) { return num != null ? Number(num).toLocaleString() : '0'; }
function formatPercent(num) { return num != null ? (Number(num) * 100).toFixed(2) + '%' : 'N/A'; }
function formatFloat(num, d = 4) { return num != null ? Number(num).toFixed(d) : 'N/A'; }

function animateCounter(element, target, duration = 1200, isPercent = false) {
    if (!element) return;
    const start = 0;
    const startTime = performance.now();
    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = start + (target - start) * eased;
        element.textContent = isPercent ? (current * 100).toFixed(1) + '%' : Math.round(current).toLocaleString();
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

function getSeverityBadge(severity) {
    const s = (severity || 'low').toLowerCase();
    return `<span class="badge-custom badge-${s}">${severity || 'Low'}</span>`;
}

function getModelDisplayName(name) {
    const names = {
        'logistic_regression': 'Logistic Regression', 'knn': 'k-Nearest Neighbors',
        'decision_tree': 'Decision Tree', 'svm': 'SVM', 'naive_bayes': 'Naive Bayes',
        'random_forest': 'Random Forest', 'gradient_boosting': 'Gradient Boosting',
        'xgboost': 'XGBoost', 'bagging': 'Bagging', 'stacking': 'Stacking'
    };
    return names[name] || name;
}

// ── Page Detection & Init ───────────────────

document.addEventListener('DOMContentLoaded', () => {
    highlightSidebar();
    setupMobileToggle();
    const path = window.location.pathname;
    if (path === '/' || path === '') initHomePage();
    else if (path === '/dataset') initDatasetPage();
    else if (path === '/preprocessing') initPreprocessingPage();
    else if (path === '/training') initTrainingPage();
    else if (path === '/evaluation') initEvaluationPage();
    else if (path === '/explainability') initExplainabilityPage();
    else if (path === '/progression') initProgressionPage();
    else if (path === '/dashboard') initDashboardPage();
    else if (path === '/results') initResultsPage();
});

function highlightSidebar() {
    const path = window.location.pathname;
    document.querySelectorAll('.sidebar-nav a').forEach(link => {
        const href = link.getAttribute('href');
        if (href === path || (path === '/' && href === '/')) {
            link.classList.add('active');
        }
    });
}

function setupMobileToggle() {
    const toggle = document.querySelector('.mobile-toggle');
    const sidebar = document.querySelector('.sidebar');
    if (toggle && sidebar) {
        toggle.addEventListener('click', () => sidebar.classList.toggle('show'));
        document.querySelector('.main-content')?.addEventListener('click', () => sidebar.classList.remove('show'));
    }
}

// ── HOME PAGE ───────────────────────────────

async function initHomePage() {
    try {
        const data = await apiCall('/api/state');
        const shape = data.dataset_shape;
        const el = (id) => document.getElementById(id);
        if (shape) {
            animateCounter(el('stat-flows'), shape[0]);
        }
        if (data.models_trained && data.models_trained.length > 0) {
            el('stat-models')?.setAttribute('data-value', data.models_trained.length);
            if(el('stat-models')) el('stat-models').textContent = data.models_trained.length;
        }
        if (data.best_model) {
            if(el('stat-best')) el('stat-best').textContent = data.best_model;
        }
    } catch (e) { /* Not loaded yet, stats stay at 0 */ }
}

// ── DATASET PAGE ────────────────────────────

let datasetInfo = null;

async function initDatasetPage() {
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');
    if (uploadArea) {
        uploadArea.addEventListener('click', () => fileInput?.click());
        uploadArea.addEventListener('dragover', (e) => { e.preventDefault(); uploadArea.classList.add('dragover'); });
        uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
        });
    }
    if (fileInput) {
        fileInput.addEventListener('change', () => { if (fileInput.files.length) uploadFile(fileInput.files[0]); });
    }
    // Check if data already loaded
    try {
        const info = await apiCall('/api/dataset/info');
        if (info.dataset_info && info.state && info.state.dataset_loaded) {
            datasetInfo = info.dataset_info;
            showDatasetInfo(info.dataset_info);
            loadPreview();
        }
    } catch(e) {}
}

async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    showLoading('dataset-results');
    try {
        const res = await fetch('/api/upload', { method: 'POST', body: formData });
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        hideLoading('dataset-results');
        datasetInfo = data.dataset_info;
        showToast('Dataset uploaded successfully!', 'success');
        showDatasetInfo(data.dataset_info);
        loadPreview();
    } catch (err) {
        hideLoading('dataset-results');
        showToast('Upload failed: ' + err.message, 'error');
    }
}

function showDatasetInfo(info) {
    const container = document.getElementById('dataset-results');
    if (!container) return;
    container.classList.remove('hidden');

    const cols = info.column_names || (Array.isArray(info.columns) ? info.columns : (info.dtypes ? Object.keys(info.dtypes) : []));

    // Populate column dropdowns
    const targetSel = document.getElementById('target-col');
    const tsSel = document.getElementById('timestamp-col');
    if (targetSel && cols.length > 0) {
        targetSel.innerHTML = '<option value="">-- Select Target Column --</option>';
        cols.forEach(c => {
            targetSel.innerHTML += `<option value="${c}">${c}</option>`;
        });
        // Auto-select common target columns
        const common = ['Label', 'label', 'attack_cat', 'Attack', 'class'];
        for (const c of common) {
            const found = cols.find(col => col.toLowerCase() === c.toLowerCase());
            if (found) { targetSel.value = found; break; }
        }
    }
    if (tsSel && cols.length > 0) {
        tsSel.innerHTML = '<option value="none">-- None --</option>';
        cols.forEach(c => {
            tsSel.innerHTML += `<option value="${c}">${c}</option>`;
        });
        const tsCommon = ['Timestamp', 'timestamp', 'Flow Start', 'stime'];
        for (const c of tsCommon) {
            const found = cols.find(col => col.toLowerCase() === c.toLowerCase());
            if (found) { tsSel.value = found; break; }
        }
    }
    // Info cards
    const infoCards = document.getElementById('info-cards');
    if (infoCards) {
        infoCards.innerHTML = `
            <div class="col-md-3"><div class="card stat-card cyan"><div class="stat-number">${formatNumber(info.shape?.[0])}</div><div class="stat-label">Total Rows</div><div class="stat-icon"><i class="fas fa-table"></i></div></div></div>
            <div class="col-md-3"><div class="card stat-card purple"><div class="stat-number">${formatNumber(info.shape?.[1])}</div><div class="stat-label">Total Columns</div><div class="stat-icon"><i class="fas fa-columns"></i></div></div></div>
            <div class="col-md-3"><div class="card stat-card amber"><div class="stat-number">${formatNumber(info.total_missing)}</div><div class="stat-label">Missing Values</div><div class="stat-icon"><i class="fas fa-exclamation-triangle"></i></div></div></div>
            <div class="col-md-3"><div class="card stat-card red"><div class="stat-number">${formatNumber(info.duplicates)}</div><div class="stat-label">Duplicates</div><div class="stat-icon"><i class="fas fa-clone"></i></div></div></div>
        `;
    }
    // Feature types
    const featureInfo = document.getElementById('feature-info');
    if (featureInfo && info.numerical_cols && info.categorical_cols) {
        featureInfo.innerHTML = `
            <div class="col-md-6"><div class="card"><h6><i class="fas fa-hashtag text-cyan"></i> Numerical Features (${info.numerical_cols.length})</h6>
            <p class="text-muted-custom" style="font-size:0.8rem">${info.numerical_cols.slice(0, 20).join(', ')}${info.numerical_cols.length > 20 ? '...' : ''}</p></div></div>
            <div class="col-md-6"><div class="card"><h6><i class="fas fa-font text-amber"></i> Categorical Features (${info.categorical_cols.length})</h6>
            <p class="text-muted-custom" style="font-size:0.8rem">${info.categorical_cols.slice(0, 20).join(', ')}${info.categorical_cols.length > 20 ? '...' : ''}</p></div></div>
        `;
    }
}

async function loadPreview() {
    try {
        const data = await apiCall('/api/dataset/preview');
        const container = document.getElementById('preview-table');
        if (!container || !data.columns) return;
        let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr>';
        data.columns.forEach(c => html += `<th>${c}</th>`);
        html += '</tr></thead><tbody>';
        (data.data || []).slice(0, 50).forEach(row => {
            html += '<tr>';
            row.forEach(val => html += `<td>${val != null ? val : ''}</td>`);
            html += '</tr>';
        });
        html += '</tbody></table></div>';
        html += `<p class="mt-1 text-muted-custom">Showing ${Math.min(50, (data.data||[]).length)} of ${data.total_rows} rows</p>`;
        container.innerHTML = html;
    } catch (e) {}
}

async function setColumns() {
    const target = document.getElementById('target-col')?.value;
    const ts = document.getElementById('timestamp-col')?.value;
    if (!target) { showToast('Please select a target column', 'warning'); return; }
    try {
        const data = await apiCall('/api/dataset/columns', 'POST', { target_col: target, timestamp_col: ts });
        showToast('Columns set successfully!', 'success');
        const dist = data.class_distribution;
        if (dist) renderClassDistribution(dist);
    } catch (e) {
        showToast('Failed to set columns: ' + e.message, 'error');
    }
}

function renderClassDistribution(dist) {
    const container = document.getElementById('class-dist-chart');
    if (!container) return;
    document.getElementById('class-dist-section')?.classList.remove('hidden');
    const classes = Object.keys(dist.counts || dist.class_counts || dist);
    const counts = Object.values(dist.counts || dist.class_counts || dist);
    const trace = { x: classes, y: counts, type: 'bar', marker: { color: '#00d4ff', line: { color: '#667eea', width: 1 } } };
    const layout = { ...darkLayout, title: { text: 'Class Distribution', font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, title: 'Class', tickangle: -45 }, yaxis: { ...darkLayout.yaxis, title: 'Count' } };
    Plotly.newPlot(container, [trace], layout, plotConfig);
    // Imbalance ratio
    const ratioEl = document.getElementById('imbalance-ratio');
    if (ratioEl && dist.imbalance_ratio) {
        ratioEl.textContent = `Imbalance Ratio (max/min): ${formatFloat(dist.imbalance_ratio, 1)}`;
    }
}

// ── PREPROCESSING PAGE ──────────────────────

async function initPreprocessingPage() {}

async function runPreprocessing() {
    const btn = document.getElementById('preprocess-btn');
    if (btn) { btn.disabled = true; btn.innerHTML = '<div class="spinner spinner-sm"></div> Running Preprocessing...'; }
    const options = {
        outlier_method: document.querySelector('input[name="outlier"]:checked')?.value || 'clip',
        feature_selection_method: document.getElementById('feat-sel-method')?.value || 'mutual_info',
        n_features: parseInt(document.getElementById('n-features')?.value || 50),
        pca: document.getElementById('pca-check')?.checked || false,
        pca_components: parseInt(document.getElementById('pca-components')?.value || 10),
        correlation_threshold: parseFloat(document.getElementById('corr-threshold')?.value || 0.95),
        test_size: parseFloat(document.getElementById('test-size')?.value || 0.15),
        val_size: parseFloat(document.getElementById('val-size')?.value || 0.15),
    };
    showLoading('preprocess-results');
    try {
        const data = await apiCall('/api/preprocess', 'POST', options);
        showToast('Preprocessing complete!', 'success');
        renderPreprocessingSummary(data.summary);
    } catch (e) {
        showToast('Preprocessing failed: ' + e.message, 'error');
        hideLoading('preprocess-results');
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = '<i class="fas fa-play"></i> Run Preprocessing'; }
    }
}

function renderPreprocessingSummary(summary) {
    const container = document.getElementById('preprocess-results');
    if (!container) return;
    container.innerHTML = '';
    container.classList.remove('hidden');
    const items = [
        { icon: 'fa-database', label: 'Original Size', value: summary.original_shape?.join(' × ') || 'N/A' },
        { icon: 'fa-compress', label: 'Final Size', value: summary.final_shape?.join(' × ') || 'N/A' },
        { icon: 'fa-wrench', label: 'Missing Handled', value: formatNumber(summary.missing_handled) },
        { icon: 'fa-clone', label: 'Duplicates Removed', value: formatNumber(summary.duplicates_removed) },
        { icon: 'fa-minus-circle', label: 'Features Removed', value: formatNumber(summary.features_removed) },
        { icon: 'fa-check-circle', label: 'Features Selected', value: formatNumber(summary.features_selected) },
        { icon: 'fa-balance-scale', label: 'Scaling', value: summary.scaling_method || 'StandardScaler' },
        { icon: 'fa-chart-pie', label: 'Train / Val / Test', value: `${summary.train_size || 'N/A'} / ${summary.val_size || 'N/A'} / ${summary.test_size || 'N/A'}` },
    ];
    let html = '<div class="summary-grid">';
    items.forEach(item => {
        html += `<div class="summary-item"><i class="fas ${item.icon} text-cyan" style="font-size:1.5rem;margin-bottom:0.5rem"></i><div class="value">${item.value}</div><div class="label">${item.label}</div></div>`;
    });
    html += '</div>';
    container.innerHTML = html;
}

async function applyImbalance() {
    const strategy = document.querySelector('input[name="imbalance"]:checked')?.value || 'none';
    showLoading('imbalance-results');
    try {
        const data = await apiCall('/api/imbalance', 'POST', { strategy });
        showToast(`Imbalance strategy '${strategy}' applied!`, 'success');
        renderImbalanceResults(data.result);
    } catch (e) {
        showToast('Failed: ' + e.message, 'error');
        hideLoading('imbalance-results');
    }
}

async function compareImbalance() {
    const btn = event?.target;
    if (btn) { btn.disabled = true; btn.innerHTML = '<div class="spinner spinner-sm"></div> Comparing Strategies...'; }
    showLoading('imbalance-comparison');
    try {
        const data = await apiCall('/api/imbalance/compare', 'POST');
        showToast('Comparison complete!', 'success');
        renderImbalanceComparison(data.comparison);
    } catch (e) {
        showToast('Comparison failed: ' + e.message, 'error');
        hideLoading('imbalance-comparison');
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = '<i class="fas fa-chart-bar"></i> Compare All Strategies'; }
    }
}

function renderImbalanceResults(result) {
    const container = document.getElementById('imbalance-results');
    if (!container) return;
    container.classList.remove('hidden');
    const before = result.distribution_before || {};
    const after = result.distribution_after || {};
    const classes = [...new Set([...Object.keys(before), ...Object.keys(after)])];
    const traces = [
        { x: classes, y: classes.map(c => before[c] || 0), name: 'Before', type: 'bar', marker: { color: '#667eea' } },
        { x: classes, y: classes.map(c => after[c] || 0), name: 'After', type: 'bar', marker: { color: '#00d4ff' } },
    ];
    const layout = { ...darkLayout, barmode: 'group', title: { text: 'Class Distribution: Before vs After', font: { color: '#fff' } },
        xaxis: { ...darkLayout.xaxis, tickangle: -45 }, yaxis: { ...darkLayout.yaxis, title: 'Count' } };
    const chartDiv = document.getElementById('imbalance-chart') || container;
    if (document.getElementById('imbalance-chart')) {
        Plotly.newPlot('imbalance-chart', traces, layout, plotConfig);
    } else {
        container.innerHTML = '<div id="imbalance-chart"></div>';
        Plotly.newPlot('imbalance-chart', traces, layout, plotConfig);
    }
}

function renderImbalanceComparison(rawComparison) {
    const container = document.getElementById('imbalance-comparison');
    if (!container || !rawComparison) return;
    container.classList.remove('hidden');
    // Unwrap { comparison: {...}, recommendation: "..." } if nested
    const comparison = (rawComparison.comparison && typeof rawComparison.comparison === 'object')
        ? rawComparison.comparison
        : rawComparison;
    let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Strategy</th><th>Macro-F1</th><th>Weighted-F1</th><th>Precision</th><th>Recall</th></tr></thead><tbody>';
    let best = rawComparison.recommendation || '', bestF1 = -1;
    const strategies = Object.keys(comparison);
    strategies.forEach(s => {
        const m = comparison[s] || {};
        const f1 = m.macro_f1 || 0;
        if (f1 > bestF1) { bestF1 = f1; if (!rawComparison.recommendation) best = s; }
    });
    if (best && comparison[best]) {
        bestF1 = comparison[best].macro_f1 || bestF1;
    }
    strategies.forEach(s => {
        const m = comparison[s] || {};
        const cls = s === best ? 'highlight' : '';
        html += `<tr class="${cls}"><td>${s}</td><td>${formatFloat(m.macro_f1)}</td><td>${formatFloat(m.weighted_f1)}</td><td>${formatFloat(m.precision)}</td><td>${formatFloat(m.recall)}</td></tr>`;
    });
    html += '</tbody></table></div>';
    html += `<div class="card recommendation-card mt-2"><h5><i class="fas fa-star"></i> Recommendation</h5><p>Best strategy by Macro-F1: <strong>${best}</strong> (${formatFloat(bestF1)})</p></div>`;
    container.innerHTML = html;
    // Chart
    const chartDiv = document.createElement('div');
    chartDiv.id = 'imbalance-comp-chart';
    container.appendChild(chartDiv);
    const trace = { x: strategies, y: strategies.map(s => (comparison[s] || {}).macro_f1 || 0), type: 'bar', marker: { color: strategies.map(s => s === best ? '#00ff88' : '#00d4ff') } };
    Plotly.newPlot(chartDiv, [trace], { ...darkLayout, title: { text: 'Macro-F1 by Strategy', font: { color: '#fff' } } }, plotConfig);
}

// ── TRAINING PAGE ───────────────────────────

async function initTrainingPage() {
    try {
        const data = await apiCall('/api/models/available');
        const container = document.getElementById('model-checkboxes');
        if (container && data.models) {
            container.innerHTML = '';
            data.models.forEach(m => {
                container.innerHTML += `
                <div class="form-check form-check-inline" style="min-width:200px">
                    <input class="form-check-input" type="checkbox" value="${m}" id="chk-${m}">
                    <label class="form-check-label" for="chk-${m}">${getModelDisplayName(m)}</label>
                </div>`;
            });
        }
    } catch (e) {}
}

function selectAllModels() {
    document.querySelectorAll('#model-checkboxes input[type="checkbox"]').forEach(cb => cb.checked = true);
}
function deselectAllModels() {
    document.querySelectorAll('#model-checkboxes input[type="checkbox"]').forEach(cb => cb.checked = false);
}

async function trainModels() {
    const checked = Array.from(document.querySelectorAll('#model-checkboxes input:checked')).map(cb => cb.value);
    if (!checked.length) { showToast('Select at least one model', 'warning'); return; }
    const tune = document.getElementById('tune-check')?.checked || false;
    const cvFolds = parseInt(document.getElementById('cv-folds')?.value || 3);
    const btn = document.getElementById('train-btn');
    if (btn) { btn.disabled = true; btn.innerHTML = '<div class="spinner spinner-sm"></div> Training...'; }
    showLoading('training-results');
    try {
        const data = await apiCall('/api/train', 'POST', { model_names: checked, tune, cv_folds: cvFolds });
        showToast('Training complete!', 'success');
        renderTrainingResults(data.results, data.best_model);
    } catch (e) {
        showToast('Training failed: ' + e.message, 'error');
        hideLoading('training-results');
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = '<i class="fas fa-play"></i> Train Selected Models'; }
    }
}

function renderTrainingResults(results, bestModel) {
    const container = document.getElementById('training-results');
    if (!container) return;
    container.classList.remove('hidden');
    let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Training Time</th><th>Status</th></tr></thead><tbody>';
    Object.entries(results).forEach(([name, r]) => {
        const cls = name === bestModel ? 'highlight' : '';
        const badge = r.status === 'success' ? '<span class="badge-custom badge-low">Success</span>' : `<span class="badge-custom badge-critical">Error</span>`;
        html += `<tr class="${cls}"><td>${getModelDisplayName(name)}${name === bestModel ? ' <i class="fas fa-crown text-amber"></i>' : ''}</td><td>${formatFloat(r.accuracy)}</td><td>${formatFloat(r.f1_macro)}</td><td>${r.training_time ? r.training_time.toFixed(2) + 's' : 'N/A'}</td><td>${badge}</td></tr>`;
    });
    html += '</tbody></table></div>';
    if (bestModel) html += `<div class="card highlight-card mt-2"><p><i class="fas fa-trophy text-amber"></i> Best Model (by Macro-F1): <strong>${getModelDisplayName(bestModel)}</strong></p></div>`;
    container.innerHTML = html;
    // Populate learning curve dropdown
    const lcSelect = document.getElementById('lc-model-select');
    if (lcSelect) {
        lcSelect.innerHTML = '<option value="">-- Select Model --</option>';
        Object.keys(results).filter(n => results[n].status === 'success').forEach(n => {
            lcSelect.innerHTML += `<option value="${n}">${getModelDisplayName(n)}</option>`;
        });
    }
}

async function loadLearningCurve() {
    const model = document.getElementById('lc-model-select')?.value;
    if (!model) return;
    showLoading('learning-curve-chart');
    try {
        const data = await apiCall(`/api/learning-curve/${model}`);
        const el = document.getElementById('learning-curve-chart');
        if (el) el.innerHTML = '';
        const d = data.data;
        const traces = [
            { x: d.train_sizes, y: d.train_scores_mean, name: 'Training Score', mode: 'lines+markers', line: { color: '#00d4ff' } },
            { x: d.train_sizes, y: d.val_scores_mean, name: 'Validation Score', mode: 'lines+markers', line: { color: '#ff4444' } },
        ];
        Plotly.newPlot('learning-curve-chart', traces, { ...darkLayout, title: { text: `Learning Curve: ${getModelDisplayName(model)}`, font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, title: 'Training Examples' }, yaxis: { ...darkLayout.yaxis, title: 'Score' } }, plotConfig);
    } catch (e) { showToast('Failed to load learning curve: ' + e.message, 'error'); hideLoading('learning-curve-chart'); }
}

async function loadValidationCurve() {
    const model = document.getElementById('lc-model-select')?.value;
    if (!model) return;
    showLoading('validation-curve-chart');
    try {
        const data = await apiCall(`/api/validation-curve/${model}`);
        const el = document.getElementById('validation-curve-chart');
        if (el) el.innerHTML = '';
        const d = data.data;
        const traces = [
            { x: d.param_range.map(String), y: d.train_scores_mean, name: 'Training Score', mode: 'lines+markers', line: { color: '#00d4ff' } },
            { x: d.param_range.map(String), y: d.val_scores_mean, name: 'Validation Score', mode: 'lines+markers', line: { color: '#ff4444' } },
        ];
        Plotly.newPlot('validation-curve-chart', traces, { ...darkLayout, title: { text: `Validation Curve: ${getModelDisplayName(model)}`, font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, title: d.param_name || 'Parameter Value' }, yaxis: { ...darkLayout.yaxis, title: 'Score' } }, plotConfig);
    } catch (e) { showToast('Failed to load validation curve: ' + e.message, 'error'); hideLoading('validation-curve-chart'); }
}

// ── EVALUATION PAGE ─────────────────────────

let evalData = {};
let evalBestModel = '';

async function initEvaluationPage() {
    try {
        const data = await apiCall('/api/evaluation');
        if (data.error) { document.getElementById('eval-content')?.classList.add('hidden'); document.getElementById('eval-empty')?.classList.remove('hidden'); return; }
        evalData = data.results;
        evalBestModel = data.best_model;
        document.getElementById('eval-content')?.classList.remove('hidden');
        document.getElementById('eval-empty')?.classList.add('hidden');
        // Model selector
        const sel = document.getElementById('eval-model-select');
        if (sel) {
            sel.innerHTML = '';
            Object.keys(evalData).forEach(m => {
                sel.innerHTML += `<option value="${m}" ${m === evalBestModel ? 'selected' : ''}>${getModelDisplayName(m)}</option>`;
            });
            sel.addEventListener('change', () => {
                updateEvalView(sel.value);
                showToast(`Showing details for ${getModelDisplayName(sel.value)}`, 'info');
            });
        }
        renderModelComparison();
        updateEvalView(evalBestModel || Object.keys(evalData)[0]);
    } catch (e) {
        document.getElementById('eval-empty')?.classList.remove('hidden');
    }
}

function renderModelComparison() {
    const container = document.getElementById('model-comparison-table');
    if (!container) return;
    let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Weighted-F1</th><th>ROC-AUC</th><th>Train Time</th><th>Inference Time</th></tr></thead><tbody>';
    Object.entries(evalData).forEach(([name, r]) => {
        const cls = name === evalBestModel ? 'highlight' : '';
        html += `<tr class="${cls}"><td>${getModelDisplayName(name)}${name === evalBestModel ? ' <i class="fas fa-crown text-amber"></i>' : ''}</td><td>${formatFloat(r.accuracy)}</td><td>${formatFloat(r.f1_macro)}</td><td>${formatFloat(r.f1_weighted)}</td><td>${formatFloat(r.roc_auc)}</td><td>${r.training_time?.toFixed(2) || 'N/A'}s</td><td>${r.inference_time?.toFixed(4) || 'N/A'}s</td></tr>`;
    });
    html += '</tbody></table></div><p class="text-muted-custom mt-1"><i class="fas fa-info-circle"></i> Best model selected by Macro-F1, not accuracy, due to class imbalance.</p>';
    container.innerHTML = html;
    // Comparison chart
    const models = Object.keys(evalData);
    const traces = ['accuracy', 'f1_macro', 'f1_weighted'].map((metric, i) => ({
        x: models.map(getModelDisplayName), y: models.map(m => evalData[m][metric] || 0),
        name: metric === 'f1_macro' ? 'Macro-F1' : metric === 'f1_weighted' ? 'Weighted-F1' : 'Accuracy',
        type: 'bar'
    }));
    Plotly.newPlot('model-comparison-chart', traces, { ...darkLayout, barmode: 'group', title: { text: 'Model Comparison', font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, tickangle: -30 } }, plotConfig);
}

function updateEvalView(modelName) {
    const r = evalData[modelName];
    if (!r) return;
    showNormalized = false;
    const displayName = getModelDisplayName(modelName);
    const summaryEl = document.getElementById('eval-model-summary');
    if (summaryEl) {
        summaryEl.innerHTML = `
            <div class="col-6 col-md-3"><div class="p-2 rounded" style="background:rgba(255,255,255,0.04)"><small class="text-muted-custom d-block">Accuracy</small><strong class="text-cyan">${formatFloat(r.accuracy)}</strong></div></div>
            <div class="col-6 col-md-3"><div class="p-2 rounded" style="background:rgba(255,255,255,0.04)"><small class="text-muted-custom d-block">Macro-F1</small><strong class="text-cyan">${formatFloat(r.f1_macro)}</strong></div></div>
            <div class="col-6 col-md-3"><div class="p-2 rounded" style="background:rgba(255,255,255,0.04)"><small class="text-muted-custom d-block">Weighted-F1</small><strong class="text-cyan">${formatFloat(r.f1_weighted)}</strong></div></div>
            <div class="col-6 col-md-3"><div class="p-2 rounded" style="background:rgba(255,255,255,0.04)"><small class="text-muted-custom d-block">ROC-AUC</small><strong class="text-cyan">${formatFloat(r.roc_auc)}</strong></div></div>
        `;
    }
    // Per-class metrics
    const pcContainer = document.getElementById('per-class-table');
    if (pcContainer && r.per_class_metrics) {
        let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead><tbody>';
        r.per_class_metrics.forEach(m => {
            html += `<tr><td>${m.class_name}</td><td>${formatFloat(m.precision)}</td><td>${formatFloat(m.recall)}</td><td>${formatFloat(m.f1)}</td><td>${m.support}</td></tr>`;
        });
        html += '</tbody></table></div>';
        pcContainer.innerHTML = html;
        // F1 bar chart
        const names = r.per_class_metrics.map(m => String(m.class_name));
        const f1s = r.per_class_metrics.map(m => Number(m.f1) || 0);
        Plotly.newPlot('per-class-chart', [{
            y: names,
            x: f1s,
            type: 'bar',
            orientation: 'h',
            marker: { color: '#00d4ff' }
        }], {
            ...darkLayout,
            title: { text: `Per-Class F1 Score — ${displayName}`, font: { color: '#fff' } },
            margin: { l: 170, r: 30, t: 50, b: 60 },
            xaxis: { ...darkLayout.xaxis, title: 'F1 Score', range: [0, 1] },
            yaxis: { ...darkLayout.yaxis, type: 'category', automargin: true },
            height: Math.max(400, names.length * 32 + 120)
        }, plotConfig);
    }
    // Confusion Matrix
    if (r.confusion_matrix && r.class_names) {
        renderConfusionMatrix(r.confusion_matrix, r.class_names, false, displayName);
    }
    // Error analysis
    if (r.error_analysis || (r.confusion_matrix && r.class_names)) {
        renderErrorAnalysis(r);
    }
}

let showNormalized = false;
function toggleConfusionMatrix() {
    showNormalized = !showNormalized;
    const sel = document.getElementById('eval-model-select');
    const model = sel?.value || evalBestModel;
    const r = evalData[model];
    if (r) renderConfusionMatrix(showNormalized ? r.confusion_matrix_normalized : r.confusion_matrix, r.class_names, showNormalized, getModelDisplayName(model));
}

function renderConfusionMatrix(matrix, classNames, normalized, modelLabel = '') {
    if (!matrix || !classNames) return;
    const labels = classNames.map(String);
    const trace = {
        z: matrix,
        x: labels,
        y: labels,
        type: 'heatmap',
        xgap: 1,
        ygap: 1,
        colorscale: [[0, '#0f1636'], [0.5, '#667eea'], [1, '#00d4ff']],
        showscale: true,
        text: matrix.map(row => row.map(v => normalized ? Number(v).toFixed(2) : v)),
        texttemplate: '%{text}',
        textfont: { color: 'white', size: 10 }
    };
    const titleSuffix = modelLabel ? ` — ${modelLabel}` : '';
    Plotly.newPlot('confusion-matrix-chart', [trace], {
        ...darkLayout,
        title: { text: `Confusion Matrix${normalized ? ' (Normalized)' : ''}${titleSuffix}`, font: { color: '#fff' } },
        margin: { l: 180, r: 40, t: 60, b: 140 },
        xaxis: { ...darkLayout.xaxis, type: 'category', title: 'Predicted', tickangle: -45, automargin: true },
        yaxis: { ...darkLayout.yaxis, type: 'category', title: 'Actual', autorange: 'reversed', automargin: true },
        height: Math.max(500, labels.length * 42 + 200)
    }, plotConfig);
}

function renderErrorAnalysis(r) {
    const container = document.getElementById('error-analysis');
    if (!container) return;
    // Build from confusion matrix
    const cm = r.confusion_matrix;
    const names = r.class_names;
    if (!cm || !names) return;
    let errors = [];
    for (let i = 0; i < cm.length; i++) {
        for (let j = 0; j < cm[i].length; j++) {
            if (i !== j && cm[i][j] > 0) {
                errors.push({ true_class: names[i], predicted_class: names[j], count: cm[i][j] });
            }
        }
    }
    errors.sort((a, b) => b.count - a.count);
    let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>True Class</th><th>Predicted As</th><th>Count</th></tr></thead><tbody>';
    errors.slice(0, 15).forEach(e => {
        html += `<tr><td>${e.true_class}</td><td>${e.predicted_class}</td><td>${e.count}</td></tr>`;
    });
    html += '</tbody></table></div>';
    container.innerHTML = html;
}

// ── EXPLAINABILITY PAGE ─────────────────────

async function initExplainabilityPage() {
    try {
        const st = await apiCall('/api/state');
        const sel = document.getElementById('xai-model-select');
        if (sel && st.models_trained) {
            sel.innerHTML = '';
            st.models_trained.forEach(m => sel.innerHTML += `<option value="${m}">${getModelDisplayName(m)}</option>`);
        }
    } catch(e) {}
}

async function runExplainability() {
    const btn = event?.target;
    if (btn) { btn.disabled = true; btn.innerHTML = '<div class="spinner spinner-sm"></div> Running XAI...'; }
    const model = document.getElementById('xai-model-select')?.value;
    showLoading('xai-results');
    try {
        const data = await apiCall('/api/explainability', 'POST', { model_name: model });
        hideLoading('xai-results');
        showToast('Explainability analysis complete!', 'success');
        const r = data.result;
        document.getElementById('xai-results')?.classList.remove('hidden');
        // Feature importance (fallback to permutation importance if model has none)
        const fiSource = (r.feature_importance && r.feature_importance.length > 0)
            ? r.feature_importance
            : r.permutation_importance;
        const usingPerm = !(r.feature_importance && r.feature_importance.length > 0);
        if (fiSource && fiSource.length > 0) {
            const fi = fiSource.slice(0, 20);
            Plotly.newPlot('feature-importance-chart',
                [{ y: fi.map(f => f[0]), x: fi.map(f => f[1]), type: 'bar', orientation: 'h', marker: { color: usingPerm ? '#667eea' : '#00d4ff' } }],
                { ...darkLayout, title: { text: `Top 20 ${usingPerm ? 'Permutation' : 'Feature'} Importance`, font: { color: '#fff' } }, yaxis: { ...darkLayout.yaxis, automargin: true }, height: 500 }, plotConfig);
        }
        // SHAP summary
        const img = document.getElementById('shap-summary-img');
        const shapStatus = document.getElementById('shap-status');
        if (r.shap_summary_plot) {
            if (img) { img.src = 'data:image/png;base64,' + r.shap_summary_plot; img.style.display = 'block'; }
            if (shapStatus) shapStatus.textContent = '';
        } else {
            if (img) { img.src = ''; img.style.display = 'none'; }
            if (shapStatus) shapStatus.textContent = r.shap_message || r.shap_error || 'SHAP summary plot is not available for this model type.';
        }
        // Store for permutation toggle
        window._xaiResult = r;
    } catch (e) {
        showToast('Explainability failed: ' + e.message, 'error');
        hideLoading('xai-results');
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = '<i class="fas fa-play"></i> Run Analysis'; }
    }
}

function toggleImportanceType() {
    const r = window._xaiResult;
    if (!r) return;
    const btn = document.getElementById('toggle-importance-btn');
    const showPerm = btn?.dataset.showing !== 'permutation';
    const data = showPerm ? r.permutation_importance : r.feature_importance;
    if (!data) return;
    const fi = data.slice(0, 20);
    Plotly.newPlot('feature-importance-chart',
        [{ y: fi.map(f => f[0]), x: fi.map(f => f[1]), type: 'bar', orientation: 'h', marker: { color: showPerm ? '#667eea' : '#00d4ff' } }],
        { ...darkLayout, title: { text: `Top 20 ${showPerm ? 'Permutation' : 'Model-Based'} Importance`, font: { color: '#fff' } }, yaxis: { ...darkLayout.yaxis, automargin: true }, height: 500 }, plotConfig);
    if (btn) { btn.dataset.showing = showPerm ? 'permutation' : 'model'; btn.textContent = showPerm ? 'Show Model-Based' : 'Show Permutation'; }
}

async function explainInstance() {
    const model = document.getElementById('xai-model-select')?.value;
    const idx = parseInt(document.getElementById('instance-idx')?.value || 0);
    showLoading('instance-explanation');
    try {
        const data = await apiCall('/api/explain/instance', 'POST', { model_name: model, instance_idx: idx });
        const r = data.result;
        const container = document.getElementById('instance-explanation');
        container.classList.remove('hidden');
        let html = '';
        // Prediction
        if (r.prediction && !r.prediction.error) {
            html += `<div class="card highlight-card"><h6>Prediction</h6><p>Class: <strong>${r.prediction.predicted_class}</strong></p>`;
            if (r.prediction.probabilities) {
                html += '<p>Confidence: ' + (Math.max(...r.prediction.probabilities) * 100).toFixed(1) + '%</p>';
            }
            html += '</div>';
        }
        // LIME
        if (r.lime && !r.lime.error && r.lime.feature_weights) {
            html += '<div class="card"><h6><i class="fas fa-search text-cyan"></i> LIME Explanation</h6>';
            html += '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Feature</th><th>Weight</th></tr></thead><tbody>';
            r.lime.feature_weights.slice(0, 10).forEach(fw => {
                const color = fw[1] > 0 ? '#ff4444' : '#00d4ff';
                html += `<tr><td>${fw[0]}</td><td style="color:${color}">${fw[1].toFixed(4)}</td></tr>`;
            });
            html += '</tbody></table></div>';
            if (r.lime.plain_explanation) {
                html += `<div class="card disclaimer-card mt-2"><p>${r.lime.plain_explanation}</p></div>`;
            }
            html += '</div>';
            // LIME chart
            const lfw = r.lime.feature_weights.slice(0, 10);
            html += '<div id="lime-chart" class="mt-2"></div>';
        }
        html += '<div class="card disclaimer-card mt-2"><i class="fas fa-exclamation-triangle"></i><p>These are model attributions, not confirmed attack evidence. Feature contributions show correlation, not causation.</p></div>';
        container.innerHTML = html;
        // Render LIME chart
        if (r.lime && r.lime.feature_weights) {
            const lfw = r.lime.feature_weights.slice(0, 10);
            Plotly.newPlot('lime-chart', [{
                y: lfw.map(f => f[0]), x: lfw.map(f => f[1]), type: 'bar', orientation: 'h',
                marker: { color: lfw.map(f => f[1] > 0 ? '#ff4444' : '#00d4ff') }
            }], { ...darkLayout, title: { text: 'Feature Contributions', font: { color: '#fff' } }, yaxis: { ...darkLayout.yaxis, automargin: true }, height: 350 }, plotConfig);
        }
    } catch (e) {
        showToast('Explanation failed: ' + e.message, 'error');
        hideLoading('instance-explanation');
    }
}

// ── PROGRESSION PAGE ────────────────────────

async function initProgressionPage() {}

async function runProgressionAnalysis() {
    const btn = event?.target;
    if (btn) { btn.disabled = true; btn.innerHTML = '<div class="spinner spinner-sm"></div> Running Progression Analysis...'; }
    const windowMin = parseInt(document.getElementById('window-size')?.value || 5);
    showLoading('progression-results');
    try {
        const [regData, tsData] = await Promise.all([
            apiCall('/api/regression', 'POST', { window_minutes: windowMin }),
            apiCall('/api/timeseries', 'POST', { window_minutes: windowMin }),
        ]);
        hideLoading('progression-results');
        showToast('Analysis complete!', 'success');
        document.getElementById('progression-results')?.classList.remove('hidden');
        renderRiskScoring(regData.result);
        renderTimeSeriesResults(tsData.result);
    } catch (e) {
        showToast('Analysis failed: ' + e.message, 'error');
        hideLoading('progression-results');
    } finally {
        if (btn) { btn.disabled = false; btn.innerHTML = '<i class="fas fa-play"></i> Run Analysis'; }
    }
}

function renderRiskScoring(result) {
    if (!result) return;
    // Regression comparison table
    const models = result.regression_models;
    if (models) {
        const container = document.getElementById('regression-table');
        if (container) {
            let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>R²</th></tr></thead><tbody>';
            Object.entries(models).forEach(([name, m]) => {
                if (m.error) { html += `<tr><td>${name}</td><td colspan="3">${m.error}</td></tr>`; }
                else { html += `<tr><td>${name}</td><td>${formatFloat(m.rmse)}</td><td>${formatFloat(m.mae)}</td><td>${formatFloat(m.r2)}</td></tr>`; }
            });
            html += '</tbody></table></div>';
            container.innerHTML = html;
        }
        // Actual vs predicted chart for best model
        const best = Object.entries(models).filter(([,m]) => !m.error).sort((a,b) => (b[1].r2||0) - (a[1].r2||0))[0];
        if (best && best[1].actual_vs_predicted) {
            const avp = best[1].actual_vs_predicted;
            Plotly.newPlot('regression-scatter', [
                { x: avp.actual, y: avp.predicted, mode: 'markers', type: 'scatter', marker: { color: '#00d4ff', size: 6 }, name: 'Data' },
                { x: [Math.min(...avp.actual), Math.max(...avp.actual)], y: [Math.min(...avp.actual), Math.max(...avp.actual)], mode: 'lines', line: { color: '#ff4444', dash: 'dash' }, name: 'Perfect' }
            ], { ...darkLayout, title: { text: 'Actual vs Predicted Risk Score', font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, title: 'Actual' }, yaxis: { ...darkLayout.yaxis, title: 'Predicted' } }, plotConfig);
        }
    }
}

function renderTimeSeriesResults(result) {
    if (!result) return;
    // Time series chart
    const ts = result.time_series;
    if (ts && ts.length > 0) {
        const indices = ts.map((_, i) => i);
        const traces = [{ x: indices, y: ts.map(t => t.attack_fraction || 0), name: 'Attack Fraction', mode: 'lines', line: { color: '#00d4ff' } }];
        // Moving averages
        if (result.moving_averages) {
            const ma = result.moving_averages;
            const keys = Object.keys(ma[0] || {}).filter(k => k.startsWith('MA'));
            keys.forEach((k, i) => {
                const colors = ['#667eea', '#ff8800', '#00ff88'];
                traces.push({ x: indices, y: ma.map(m => m[k]), name: k, mode: 'lines', line: { color: colors[i % 3], dash: 'dash' } });
            });
        }
        Plotly.newPlot('timeseries-chart', traces, { ...darkLayout, title: { text: 'Attack Fraction Over Time Windows', font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, title: 'Time Window' }, yaxis: { ...darkLayout.yaxis, title: 'Attack Fraction' } }, plotConfig);
    }
    // Stationarity
    const stat = result.stationarity;
    if (stat) {
        const statContainer = document.getElementById('stationarity-result');
        if (statContainer) {
            const icon = stat.is_stationary ? '<i class="fas fa-check-circle text-green"></i>' : '<i class="fas fa-times-circle text-red"></i>';
            statContainer.innerHTML = `<p>${icon} ADF Statistic: ${formatFloat(stat.adf_statistic)} | p-value: ${formatFloat(stat.p_value)} | Stationary: ${stat.is_stationary ? 'Yes' : 'No'}</p>`;
        }
    }
    // ARIMA
    if (result.arima && !result.arima.error) {
        const a = result.arima;
        const trainLen = ts.length - (a.actual_test?.length || 0);
        const traces = [];
        if (a.actual_test) {
            const testIdx = a.actual_test.map((_, i) => trainLen + i);
            traces.push({ x: testIdx, y: a.actual_test, name: 'Actual (Test)', mode: 'lines', line: { color: '#00d4ff' } });
        }
        if (a.forecast) {
            const fcIdx = a.forecast.map((_, i) => trainLen + i);
            traces.push({ x: fcIdx, y: a.forecast, name: 'Forecast', mode: 'lines', line: { color: '#ff4444', dash: 'dash' } });
        }
        Plotly.newPlot('arima-chart', traces, { ...darkLayout, title: { text: `ARIMA${a.order ? JSON.stringify(a.order) : ''} Forecast`, font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, title: 'Time Window' }, yaxis: { ...darkLayout.yaxis, title: 'Risk Score' } }, plotConfig);
        const arimaInfo = document.getElementById('arima-info');
        if (arimaInfo) arimaInfo.innerHTML = `<p>Order: ${JSON.stringify(a.order)} | AIC: ${formatFloat(a.aic)}</p>`;
    }
    // Progression alerts
    const alerts = result.progression_alerts;
    if (alerts && alerts.length > 0) {
        const container = document.getElementById('progression-alerts-table');
        if (container) {
            let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Window</th><th>Type</th><th>Severity</th><th>Description</th></tr></thead><tbody>';
            alerts.forEach(a => {
                html += `<tr><td>${a.window_start || a.window || 'N/A'}</td><td>${a.alert_type || 'N/A'}</td><td>${getSeverityBadge(a.severity)}</td><td>${a.description || ''}</td></tr>`;
            });
            html += '</tbody></table></div>';
            container.innerHTML = html;
        }
        // Timeline chart
        const timelineDiv = document.getElementById('progression-timeline');
        if (timelineDiv) {
            const sevColors = { 'Critical': '#ff4444', 'High': '#ff8800', 'Medium': '#ffaa00', 'Low': '#00ff88' };
            const trace = {
                x: alerts.map((a, i) => a.window_start || i),
                y: alerts.map(a => a.risk_score || ({'Critical': 4, 'High': 3, 'Medium': 2, 'Low': 1}[a.severity] || 1)),
                mode: 'markers+lines',
                marker: { size: 12, color: alerts.map(a => sevColors[a.severity] || '#00d4ff') },
                line: { color: 'rgba(255,255,255,0.3)' },
                text: alerts.map(a => `${a.severity}: ${a.description || ''}`),
                hoverinfo: 'text'
            };
            Plotly.newPlot(timelineDiv, [trace], { ...darkLayout, title: { text: 'Attack Progression Timeline', font: { color: '#fff' } }, xaxis: { ...darkLayout.xaxis, title: 'Time Window' }, yaxis: { ...darkLayout.yaxis, title: 'Severity Level' } }, plotConfig);
        }
    }
}

// ── DASHBOARD PAGE ──────────────────────────

let allAlerts = [];

async function initDashboardPage() {
    try {
        const st = await apiCall('/api/state');
        if (!st.models_trained || st.models_trained.length === 0) {
            document.getElementById('dash-empty')?.classList.remove('hidden');
            document.getElementById('dash-content')?.classList.add('hidden');
            return;
        }
        document.getElementById('dash-content')?.classList.remove('hidden');
        document.getElementById('dash-empty')?.classList.add('hidden');
        // Stats
        const shape = st.dataset_shape;
        if (shape) animateCounter(document.getElementById('dash-flows'), shape[0]);
        // Load evaluation
        const evalRes = await apiCall('/api/evaluation');
        if (evalRes.results && evalRes.best_model) {
            const best = evalRes.results[evalRes.best_model];
            if (best) {
                animateCounter(document.getElementById('dash-f1'), best.f1_macro, 1200, true);
                // Attack count
                const totalAttacks = best.per_class_metrics?.filter(m => m.class_name?.toLowerCase() !== 'benign' && m.class_name?.toLowerCase() !== 'normal').reduce((s, m) => s + (m.support || 0), 0) || 0;
                animateCounter(document.getElementById('dash-attacks'), totalAttacks);
                // Per-class F1 mini chart
                if (best.per_class_metrics) {
                    const names = best.per_class_metrics.map(m => m.class_name);
                    const f1s = best.per_class_metrics.map(m => m.f1);
                    Plotly.newPlot('dash-f1-chart', [{ y: names, x: f1s, type: 'bar', orientation: 'h', marker: { color: '#00d4ff' } }],
                        { ...darkLayout, margin: { l: 100, r: 10, t: 10, b: 30 }, height: 250, yaxis: { ...darkLayout.yaxis, automargin: true } }, { ...plotConfig, displayModeBar: false });
                }
                // Mini confusion matrix
                if (best.confusion_matrix && best.class_names) {
                    Plotly.newPlot('dash-cm-chart', [{
                        z: best.confusion_matrix_normalized || best.confusion_matrix, x: best.class_names, y: best.class_names, type: 'heatmap',
                        colorscale: [[0,'#0a0e27'],[0.5,'#667eea'],[1,'#00d4ff']], showscale: false
                    }], { ...darkLayout, margin: { l: 80, r: 10, t: 10, b: 60 }, height: 250, xaxis: { ...darkLayout.xaxis, tickangle: -45 }, yaxis: { ...darkLayout.yaxis, autorange: 'reversed' } }, { ...plotConfig, displayModeBar: false });
                }
            }
        }
        // Load alerts
        try {
            const alertRes = await apiCall('/api/alerts');
            allAlerts = alertRes.alerts || [];
            renderAlertFeed(allAlerts);
            renderAttackDistribution(allAlerts);
            animateCounter(document.getElementById('dash-alerts'), allAlerts.filter(a => a.severity === 'High' || a.severity === 'Critical').length);
            populateAlertFilters(allAlerts);
        } catch (e) {}
    } catch (e) {
        document.getElementById('dash-empty')?.classList.remove('hidden');
    }
}

function renderAlertFeed(alerts) {
    const container = document.getElementById('alert-feed-body');
    if (!container) return;
    let html = '';
    alerts.slice(0, 100).forEach((a, i) => {
        html += `<tr><td>${i + 1}</td><td>${a.timestamp || a.index || i}</td><td>${a.predicted_class || 'N/A'}</td><td>${a.confidence ? (a.confidence * 100).toFixed(1) + '%' : 'N/A'}</td><td>${getSeverityBadge(a.severity)}</td><td><button class="btn-outline-custom btn-sm-custom" onclick="explainDashAlert(${a.index || i})">Explain</button></td></tr>`;
    });
    container.innerHTML = html;
}

function populateAlertFilters(alerts) {
    const sevSel = document.getElementById('filter-severity');
    const typeSel = document.getElementById('filter-attack');
    if (typeSel) {
        const types = [...new Set(alerts.map(a => a.predicted_class).filter(Boolean))];
        typeSel.innerHTML = '<option value="">All Types</option>';
        types.forEach(t => typeSel.innerHTML += `<option value="${t}">${t}</option>`);
    }
}

function filterAlerts() {
    const sev = document.getElementById('filter-severity')?.value || '';
    const type = document.getElementById('filter-attack')?.value || '';
    let filtered = allAlerts;
    if (sev) filtered = filtered.filter(a => a.severity === sev);
    if (type) filtered = filtered.filter(a => a.predicted_class === type);
    renderAlertFeed(filtered);
}

function renderAttackDistribution(alerts) {
    const typeCounts = {};
    alerts.forEach(a => { const t = a.predicted_class || 'Unknown'; typeCounts[t] = (typeCounts[t] || 0) + 1; });
    Plotly.newPlot('attack-dist-chart', [{
        values: Object.values(typeCounts), labels: Object.keys(typeCounts), type: 'pie', hole: 0.5,
        marker: { colors: darkLayout.colorway }, textfont: { color: 'white' }
    }], { ...darkLayout, title: { text: 'Attack Type Distribution', font: { color: '#fff' } }, height: 350 }, { ...plotConfig, displayModeBar: false });
}

let replayInterval = null;
function replayTestData() {
    const btn = document.getElementById('replay-btn');
    if (replayInterval) {
        clearInterval(replayInterval);
        replayInterval = null;
        if (btn) btn.innerHTML = '<i class="fas fa-play"></i> Start Replay';
        return;
    }
    if (btn) btn.innerHTML = '<i class="fas fa-stop"></i> Stop Replay';
    const body = document.getElementById('alert-feed-body');
    if (!body) return;
    body.innerHTML = '';
    let idx = 0;
    replayInterval = setInterval(() => {
        if (idx >= allAlerts.length || idx >= 100) {
            clearInterval(replayInterval); replayInterval = null;
            if (btn) btn.innerHTML = '<i class="fas fa-play"></i> Start Replay';
            return;
        }
        const a = allAlerts[idx];
        const row = document.createElement('tr');
        row.className = 'animate-slide';
        row.innerHTML = `<td>${idx + 1}</td><td>${a.timestamp || a.index || idx}</td><td>${a.predicted_class || 'N/A'}</td><td>${a.confidence ? (a.confidence * 100).toFixed(1) + '%' : 'N/A'}</td><td>${getSeverityBadge(a.severity)}</td><td><button class="btn-outline-custom btn-sm-custom" onclick="explainDashAlert(${a.index || idx})">Explain</button></td>`;
        body.prepend(row);
        idx++;
    }, 500);
}

async function explainDashAlert(idx) {
    try {
        const data = await apiCall('/api/explain/instance', 'POST', { instance_idx: idx });
        const r = data.result;
        const modalBody = document.getElementById('explain-modal-body');
        if (!modalBody) return;
        let html = '';
        if (r.prediction) html += `<p><strong>Predicted:</strong> ${r.prediction.predicted_class} (${r.prediction.probabilities ? (Math.max(...r.prediction.probabilities) * 100).toFixed(1) + '%' : 'N/A'})</p>`;
        if (r.lime && r.lime.feature_weights) {
            html += '<h6>Feature Contributions:</h6><div id="modal-lime-chart" style="height:250px"></div>';
            if (r.lime.plain_explanation) html += `<div class="card disclaimer-card mt-2"><p>${r.lime.plain_explanation}</p></div>`;
        }
        html += '<p class="text-muted-custom mt-2" style="font-size:0.8rem"><i class="fas fa-info-circle"></i> These are model attributions, not confirmed attack evidence.</p>';
        modalBody.innerHTML = html;
        // Show modal
        const modal = new bootstrap.Modal(document.getElementById('explainModal'));
        modal.show();
        // Render chart after modal is shown
        if (r.lime && r.lime.feature_weights) {
            setTimeout(() => {
                const lfw = r.lime.feature_weights.slice(0, 8);
                Plotly.newPlot('modal-lime-chart', [{
                    y: lfw.map(f => f[0]), x: lfw.map(f => f[1]), type: 'bar', orientation: 'h',
                    marker: { color: lfw.map(f => f[1] > 0 ? '#ff4444' : '#00d4ff') }
                }], { ...darkLayout, margin: { l: 120, r: 10, t: 10, b: 30 }, height: 250 }, { ...plotConfig, displayModeBar: false });
            }, 300);
        }
    } catch (e) {
        showToast('Could not explain alert: ' + e.message, 'error');
    }
}

// ── RESULTS PAGE ────────────────────────────

async function initResultsPage() {
    try {
        const data = await apiCall('/api/report');
        if (data.error) { document.getElementById('results-empty')?.classList.remove('hidden'); return; }
        document.getElementById('results-content')?.classList.remove('hidden');
        renderReport(data.report);
    } catch (e) {
        document.getElementById('results-empty')?.classList.remove('hidden');
    }
}

function renderReport(report) {
    // Dataset summary
    const dsEl = document.getElementById('report-dataset');
    if (dsEl && report.dataset) {
        dsEl.innerHTML = `<p>Shape: ${report.dataset.shape?.join(' × ') || 'N/A'}</p><p>Missing Values: ${report.dataset.total_missing || 0}</p><p>Duplicates: ${report.dataset.duplicates || 0}</p>`;
    }
    // Preprocessing
    const prepEl = document.getElementById('report-preprocessing');
    if (prepEl && report.preprocessing) {
        const p = report.preprocessing;
        prepEl.innerHTML = Object.entries(p).map(([k, v]) => `<p><strong>${k}:</strong> ${v}</p>`).join('');
    }
    // Best model
    const bestEl = document.getElementById('report-best-model');
    if (bestEl && report.best_model && report.models[report.best_model]) {
        const m = report.models[report.best_model];
        bestEl.innerHTML = `<h5 class="gradient-text">${getModelDisplayName(report.best_model)}</h5><div class="row"><div class="col-4"><div class="metric-value">${formatFloat(m.f1_macro)}</div><small>Macro-F1</small></div><div class="col-4"><div class="metric-value">${formatFloat(m.accuracy)}</div><small>Accuracy</small></div><div class="col-4"><div class="metric-value">${formatFloat(m.f1_weighted)}</div><small>Weighted-F1</small></div></div>`;
    }
    // Model comparison
    const modelsEl = document.getElementById('report-models-table');
    if (modelsEl && report.models) {
        let html = '<div class="table-container"><table class="table-dark-custom"><thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Weighted-F1</th><th>Time</th></tr></thead><tbody>';
        Object.entries(report.models).forEach(([name, m]) => {
            const cls = name === report.best_model ? 'highlight' : '';
            html += `<tr class="${cls}"><td>${getModelDisplayName(name)}</td><td>${formatFloat(m.accuracy)}</td><td>${formatFloat(m.f1_macro)}</td><td>${formatFloat(m.f1_weighted)}</td><td>${m.training_time?.toFixed(2) || 'N/A'}s</td></tr>`;
        });
        html += '</tbody></table></div>';
        modelsEl.innerHTML = html;
    }
    // Limitations, Ethics, Future
    ['limitations', 'ethical_considerations', 'future_improvements'].forEach(key => {
        const el = document.getElementById('report-' + key.replace('_', '-'));
        if (el && report[key]) {
            el.innerHTML = '<ul>' + report[key].map(item => `<li>${item}</li>`).join('') + '</ul>';
        }
    });
}

function downloadFile(type) {
    window.location.href = '/api/download/' + type;
}

async function classifySingleFlow() {
    const textarea = document.getElementById('flow-json');
    const resultDiv = document.getElementById('classify-result');
    if (!textarea) return;
    try {
        const features = JSON.parse(textarea.value);
        const data = await apiCall('/api/predict', 'POST', { features });
        if (resultDiv) {
            resultDiv.innerHTML = `<div class="card highlight-card"><h6>Prediction Result</h6><p><strong>Class:</strong> ${data.prediction.predicted_class}</p><p><strong>Confidence:</strong> ${data.prediction.probabilities ? (Math.max(...data.prediction.probabilities) * 100).toFixed(1) + '%' : 'N/A'}</p></div>`;
            resultDiv.classList.remove('hidden');
        }
    } catch (e) {
        showToast('Classification failed: ' + e.message, 'error');
    }
}

async function resetAnalysis() {
    if (!confirm('Are you sure you want to reset all analysis? This will clear all loaded data, trained models, and results.')) return;
    try {
        await apiCall('/api/reset', 'POST');
        showToast('Analysis reset successfully!', 'success');
        setTimeout(() => window.location.href = '/', 1000);
    } catch (e) {
        showToast('Reset failed: ' + e.message, 'error');
    }
}
