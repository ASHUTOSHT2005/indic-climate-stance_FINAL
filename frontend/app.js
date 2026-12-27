'use strict';
// DOM Elements
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');

// Tab handling
document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        const target = tab.dataset.tab;
        document.querySelectorAll('.tab').forEach(t => {
            t.classList.remove('active');
            t.setAttribute('aria-selected', 'false');
        });
        document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
        tab.classList.add('active');
        tab.setAttribute('aria-selected', 'true');
        document.getElementById(`panel-${target}`).classList.add('active');
    });
});

// Example chips
document.querySelectorAll('.example-chip').forEach(chip => {
    chip.addEventListener('click', () => {
        document.getElementById('singleText').value = chip.dataset.text;
        document.getElementById('singleText').focus();
    });
});

// Helpers
function createLabelBadge(label) {
    const badge = document.createElement('span');
    badge.className = `label-badge ${label.toLowerCase()}`;
    badge.textContent = label;
    return badge;
}

function createProbBars(probabilities) {
    const container = document.createElement('div');
    container.className = 'probabilities';

    ['Pro', 'Neutral', 'Anti'].forEach(label => {
        const prob = probabilities[label] || 0;
        const item = document.createElement('div');
        item.className = 'prob-item';
        item.innerHTML = `
            <div class="prob-header ${label.toLowerCase()}">
                <span>${label}</span>
                <span class="prob-value">${(prob * 100).toFixed(1)}%</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill ${label.toLowerCase()}" style="width: ${prob * 100}%"></div>
            </div>
        `;
        container.appendChild(item);
    });
    return container;
}

function showError(elementId, message) {
    const el = document.getElementById(elementId);
    el.textContent = message;
    el.style.display = 'block';
}

function hideError(elementId) {
    document.getElementById(elementId).style.display = 'none';
}

function setLoading(btn, loading) {
    const textSpan = btn.querySelector('.btn-text');
    if (loading) {
        btn.disabled = true;
        textSpan.innerHTML = '<span class="btn-spinner"></span> Processing…';
    } else {
        btn.disabled = false;
        textSpan.textContent = textSpan.dataset.original || textSpan.textContent;
    }
}

// Store original button texts
document.querySelectorAll('.btn-text').forEach(span => {
    span.dataset.original = span.textContent;
});

const byId = id => document.getElementById(id);
async function health() {
    let ready = false;
    try {
        const response = await fetch('/health', {signal: AbortSignal.timeout(10000)});
        ready = response.ok && (await response.json()).model_loaded;
    } catch {}
    const state = ready ? 'connected' : 'disconnected';
    statusDot.className = 'status-indicator ' + state;
    statusText.className = 'status-text ' + state;
    statusText.textContent = ready ? 'Model ready' : 'Model unavailable or starting. Retrying…';
    setTimeout(health, ready ? 30000 : 10000);
}
health();

function element(tag, text, cls) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
}

function table(result, headings, rows) {
    const wrapper = element('div', undefined, 'table-container');
    const grid = element('table', undefined, 'data-table');
    const header = grid.createTHead().insertRow();
    headings.forEach(title => header.append(element('th', title)));
    const body = grid.createTBody();
    for (const cells of rows) {
        const row = body.insertRow();
        for (const value of cells) {
            const cell = row.insertCell();
            cell.textContent = value;
            cell.style.overflowWrap = 'anywhere';
            cell.style.whiteSpace = 'normal';
        }
    }
    wrapper.append(grid);
    result.append(wrapper);
}

function stats(result, total, counts) {
    const box = element('div', undefined, 'stats');
    for (const label of ['Total','Pro','Neutral','Anti']) {
        const node = element('div', undefined, 'stat');
        node.append(element('div', label === 'Total' ? total : counts[label] || 0,
                            'stat-value ' + label.toLowerCase()), element('div', label, 'stat-label'));
        box.append(node);
    }
    result.append(box);
}

async function submit(mode, path, body, display) {
    const btn = byId('btnPredict' + mode[0].toUpperCase() + mode.slice(1));
    if (btn.disabled) return;
    const result = byId(mode+'Result');
    result.replaceChildren();
    result.style.display = 'none';
    hideError(mode+'Error');
    setLoading(btn,true);
    try {
        const options = body instanceof FormData ? {body} :
            {headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)};
        const response = await fetch(path, {method:'POST', ...options, signal:AbortSignal.timeout(120000)});
        const data = await response.json().catch(() => null);
        if (!response.ok || !data) throw new Error(data?.detail || 'Service unavailable. Try again shortly.');
        display(result,data);
        result.style.display = 'block';
    } catch (error) {
        showError(mode+'Error',error.name === 'TimeoutError' ? 'Request timed out. Try fewer texts.' : error.message);
    } finally {
        setLoading(btn,false);
    }
}

for (const mode of ['Single','Batch']) {
    byId('btnClear'+mode).onclick = () => {
        const key = mode.toLowerCase();
        byId(key+'Text').value = '';
        byId(key+'Result').style.display = 'none';
        hideError(key+'Error');
    };
}
byId('btnPredictSingle').onclick = () => {
    submit('single','/predict',{text:byId('singleText').value},(result,data) => {
        const header = element('div',undefined,'result-header');
        header.append(element('span','Predicted stance','result-title'),createLabelBadge(data.label));
        result.append(header,createProbBars(data.probabilities));
    });
};
byId('btnPredictBatch').onclick = () => {
    const texts = byId('batchText').value.split('\n').map(s => s.trim()).filter(Boolean);
    submit('batch','/batch_predict',{texts},(result,{predictions}) => {
        const counts = {};
        for (const {label} of predictions) counts[label] = (counts[label] || 0)+1;
        stats(result,texts.length,counts);
        table(result,['#','Text','Label','Model score'],predictions.map((p,i) =>
            [i+1,texts[i],p.label,(p.confidence*100).toFixed(1)+'%']));
    });
};
byId('csvForm').onsubmit = event => {
    event.preventDefault();
    const file = byId('csvFile').files[0];
    if (!file || file.size>1048576) return showError('csvError','Choose a CSV up to 1 MiB.');
    const form = new FormData();
    form.append('file',file);
    form.append('group_id',byId('groupId').value);
    form.append('id_column',byId('idColumn').value);
    form.append('text_column',byId('textColumn').value);
    submit('csv','/predict_csv',form,(result,data) => {
        stats(result,data.total_predictions,data.label_distribution);
        const link = element('a','Download results CSV','btn btn-primary');
        link.download = data.output_filename;
        if (!data.csv_download.startsWith('data:text/csv;base64,')) throw new Error('Invalid CSV response');
        link.href = data.csv_download;
        result.append(link,element('p','Preview · first 10 rows','input-hint'));
        table(result,['Id','Label'],data.preview.map(row => [row.Id,row.label]));
    });
};
