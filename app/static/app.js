// FVAS front-end: upload or webcam -> POST /predict -> show result

const fileInput = document.getElementById('file-input');
const dropzone = document.getElementById('dropzone');
const dropText = document.getElementById('drop-text');
const preview = document.getElementById('preview');
const checkBtn = document.getElementById('check');
const explainBox = document.getElementById('explain');

const video = document.getElementById('video');
const snapshot = document.getElementById('snapshot');
const startCamBtn = document.getElementById('start-cam');
const captureBtn = document.getElementById('capture');

let currentFile = null;      // file from upload
let webcamDataUrl = null;    // frame from webcam
let activeTab = 'upload';

const STATUS_TEXT = {
  proceed: 'Gate open',
  action: 'Action needed',
  officer: 'Officer assistance',
  retake: 'Retake photo',
};

// ---------- tabs ----------
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    activeTab = tab.dataset.tab;
    document.getElementById('upload-pane').hidden = activeTab !== 'upload';
    document.getElementById('webcam-pane').hidden = activeTab !== 'webcam';
    updateCheckButton();
  });
});

function updateCheckButton() {
  checkBtn.disabled = activeTab === 'upload' ? !currentFile : !webcamDataUrl;
}

// ---------- upload ----------
function setFile(file) {
  if (!file) return;
  currentFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  dropText.hidden = true;
  updateCheckButton();
}

fileInput.addEventListener('change', e => setFile(e.target.files[0]));
['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.add('drag');
}));
['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.remove('drag');
}));
dropzone.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));

// ---------- webcam ----------
startCamBtn.addEventListener('click', async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = stream;
    video.hidden = false;
    snapshot.hidden = true;
    captureBtn.disabled = false;
  } catch (err) {
    alert('Could not open the camera: ' + err.message);
  }
});

captureBtn.addEventListener('click', () => {
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  webcamDataUrl = canvas.toDataURL('image/jpeg', 0.92);
  snapshot.src = webcamDataUrl;
  snapshot.hidden = false;
  video.hidden = true;
  updateCheckButton();
});

// ---------- predict ----------
checkBtn.addEventListener('click', async () => {
  checkBtn.disabled = true;
  checkBtn.textContent = 'Checking...';
  const url = '/predict' + (explainBox.checked ? '?explain=1' : '');
  try {
    let response;
    if (activeTab === 'upload') {
      const form = new FormData();
      form.append('image', currentFile);
      response = await fetch(url, { method: 'POST', body: form });
    } else {
      response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: webcamDataUrl }),
      });
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'request failed');
    showResult(data);
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    checkBtn.textContent = 'Check face';
    updateCheckButton();
  }
});

function showResult(r) {
  document.getElementById('result-empty').hidden = true;
  document.getElementById('result').hidden = false;

  const banner = document.getElementById('banner');
  banner.className = 'banner ' + r.status;
  document.getElementById('banner-status').textContent = STATUS_TEXT[r.status];
  document.getElementById('banner-message').textContent = r.message;

  document.getElementById('r-label').textContent = r.label;
  document.getElementById('r-conf').textContent = (r.confidence * 100).toFixed(1) + '%';
  document.getElementById('r-latency').textContent = r.latency_ms + ' ms';

  document.querySelectorAll('.bar-row').forEach(row => {
    const p = r.probabilities[row.dataset.class] || 0;
    row.querySelector('.bar-fill').style.width = (p * 100) + '%';
    row.querySelector('.bar-value').textContent = (p * 100).toFixed(1) + '%';
    row.classList.toggle('top', row.dataset.class === r.label);
  });

  const camBox = document.getElementById('gradcam-box');
  if (r.gradcam_png) {
    document.getElementById('gradcam').src = r.gradcam_png;
    camBox.hidden = false;
  } else {
    camBox.hidden = true;
  }

  const q = r.quality;
  document.getElementById('quality').innerHTML =
    `<li>Original size: ${q.original_size[0]} x ${q.original_size[1]} px</li>` +
    `<li>Sharpness (Laplacian variance): ${q.blur_score} (minimum 30)</li>` +
    `<li>Brightness: ${q.brightness} (allowed 25 - 235)</li>` +
    `<li>Quality check: ${q.ok ? 'passed' : 'failed - ' + q.problems.join(', ')}</li>`;
}
