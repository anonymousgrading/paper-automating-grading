"""
Instructor Review Server — Blind Grading Interface
====================================================
Serves a local web UI for the instructor to grade disagreement cases
WITHOUT seeing model scores (blind evaluation).

Usage:
    python scripts/instructor_review_server.py --dataset B
    python scripts/instructor_review_server.py --dataset C
"""

import argparse
import json
import http.server
import socketserver
import os
import webbrowser
import urllib.parse
from pathlib import Path
from datetime import datetime

ROOT_DIR = Path(__file__).resolve().parent.parent

# Parse dataset argument early (before server starts)
_parser = argparse.ArgumentParser(description="Instructor blind review server")
_parser.add_argument("--dataset", choices=["B", "C"], default="B",
                     help="Which dataset to review (default: B)")
_args = _parser.parse_args()

DATASET = _args.dataset
CASES_FILE = ROOT_DIR / "data" / "human_review" / f"high_uncertainty_cases_{DATASET}.json"
ANNOTATIONS_FILE = ROOT_DIR / "data" / "human_review" / f"instructor_annotations_{DATASET}.json"
PORT = 8765

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Instructor Blind Review</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0f1117;
    --surface: #1a1d27;
    --surface2: #22263a;
    --border: #2d3348;
    --accent: #6c63ff;
    --accent-hover: #8078ff;
    --accent-glow: rgba(108,99,255,0.15);
    --green: #34d399;
    --green-bg: rgba(52,211,153,0.1);
    --orange: #fb923c;
    --orange-bg: rgba(251,146,60,0.1);
    --red: #f87171;
    --text: #e2e8f0;
    --text-dim: #94a3b8;
    --text-muted: #64748b;
    --radius: 12px;
    --shadow: 0 4px 24px rgba(0,0,0,0.3);
  }

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    font-family: 'Inter', -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
  }

  /* ── Header ─────────────────────────────── */
  .header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 16px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
    backdrop-filter: blur(12px);
  }
  .header h1 {
    font-size: 18px;
    font-weight: 600;
    background: linear-gradient(135deg, var(--accent), #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .progress-bar-container {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .progress-text {
    font-size: 13px;
    color: var(--text-dim);
    font-weight: 500;
  }
  .progress-bar {
    width: 200px;
    height: 6px;
    background: var(--surface2);
    border-radius: 3px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), #a78bfa);
    border-radius: 3px;
    transition: width 0.4s ease;
  }
  .stats-badge {
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
  }
  .stats-done { background: var(--green-bg); color: var(--green); }
  .stats-remaining { background: var(--orange-bg); color: var(--orange); }

  /* ── Main layout ────────────────────────── */
  .container {
    max-width: 900px;
    margin: 0 auto;
    padding: 32px 24px;
  }

  /* ── Question card ──────────────────────── */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 28px;
    margin-bottom: 20px;
    box-shadow: var(--shadow);
    transition: border-color 0.2s;
  }
  .card:hover { border-color: var(--accent); }

  .card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 16px;
  }
  .question-id {
    font-size: 14px;
    font-weight: 600;
    color: var(--accent);
    padding: 4px 12px;
    background: var(--accent-glow);
    border-radius: 6px;
  }
  .max-score-badge {
    font-size: 13px;
    color: var(--text-dim);
    padding: 4px 12px;
    background: var(--surface2);
    border-radius: 6px;
  }

  .section-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: var(--text-muted);
    margin-bottom: 8px;
  }
  .question-text {
    font-size: 14px;
    line-height: 1.7;
    color: var(--text);
    white-space: pre-wrap;
    padding: 16px;
    background: var(--surface2);
    border-radius: 8px;
    border-left: 3px solid var(--accent);
    margin-bottom: 20px;
  }
  .student-answer {
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    line-height: 1.6;
    color: #c9d1d9;
    white-space: pre-wrap;
    padding: 20px;
    background: #0d1117;
    border-radius: 8px;
    border: 1px solid #21262d;
    overflow-x: auto;
    max-height: 400px;
    overflow-y: auto;
  }

  /* ── Grading form ───────────────────────── */
  .grading-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 28px;
    margin-bottom: 20px;
    box-shadow: var(--shadow);
  }
  .grading-card h3 {
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .form-group {
    margin-bottom: 20px;
  }
  .form-group label {
    display: block;
    font-size: 13px;
    font-weight: 500;
    color: var(--text-dim);
    margin-bottom: 8px;
  }
  .score-input-wrapper {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .score-input {
    width: 120px;
    padding: 12px 16px;
    font-size: 20px;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    background: var(--surface2);
    border: 2px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    text-align: center;
    outline: none;
    transition: border-color 0.2s;
  }
  .score-input:focus { border-color: var(--accent); }
  .score-input.invalid { border-color: var(--red); }
  .score-range {
    font-size: 13px;
    color: var(--text-muted);
  }
  .comment-input {
    width: 100%;
    min-height: 80px;
    padding: 12px 16px;
    font-size: 14px;
    font-family: 'Inter', sans-serif;
    background: var(--surface2);
    border: 2px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    outline: none;
    resize: vertical;
    transition: border-color 0.2s;
  }
  .comment-input:focus { border-color: var(--accent); }

  .validation-msg {
    font-size: 12px;
    color: var(--red);
    margin-top: 4px;
    display: none;
  }
  .validation-msg.show { display: block; }

  /* ── Navigation ─────────────────────────── */
  .nav-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .btn {
    padding: 10px 24px;
    font-size: 14px;
    font-weight: 500;
    font-family: 'Inter', sans-serif;
    border: none;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.2s;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }
  .btn-secondary {
    background: var(--surface2);
    color: var(--text-dim);
    border: 1px solid var(--border);
  }
  .btn-secondary:hover:not(:disabled) {
    background: var(--border);
    color: var(--text);
  }
  .btn-primary {
    background: linear-gradient(135deg, var(--accent), #8078ff);
    color: white;
    box-shadow: 0 2px 12px rgba(108,99,255,0.3);
  }
  .btn-primary:hover:not(:disabled) {
    box-shadow: 0 4px 20px rgba(108,99,255,0.5);
    transform: translateY(-1px);
  }
  .btn-save {
    background: linear-gradient(135deg, #059669, #34d399);
    color: white;
    box-shadow: 0 2px 12px rgba(52,211,153,0.3);
  }
  .btn-save:hover:not(:disabled) {
    box-shadow: 0 4px 20px rgba(52,211,153,0.5);
    transform: translateY(-1px);
  }
  .nav-center {
    font-size: 14px;
    color: var(--text-dim);
    font-weight: 500;
  }

  /* ── Saved indicator ────────────────────── */
  .saved-indicator {
    position: fixed;
    top: 80px;
    right: 24px;
    padding: 10px 20px;
    background: var(--green);
    color: #0f1117;
    font-size: 13px;
    font-weight: 600;
    border-radius: 8px;
    box-shadow: 0 4px 16px rgba(52,211,153,0.4);
    transform: translateX(200%);
    transition: transform 0.3s ease;
    z-index: 200;
  }
  .saved-indicator.show { transform: translateX(0); }

  /* ── Completion screen ──────────────────── */
  .completion {
    text-align: center;
    padding: 80px 40px;
  }
  .completion h2 {
    font-size: 28px;
    margin-bottom: 12px;
    background: linear-gradient(135deg, var(--green), #6ee7b7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .completion p { color: var(--text-dim); font-size: 16px; }

  /* ── Annotated badge ────────────────────── */
  .annotated-badge {
    font-size: 11px;
    padding: 3px 10px;
    border-radius: 12px;
    background: var(--green-bg);
    color: var(--green);
    font-weight: 600;
  }

  /* ── Quick score buttons ─────────────────── */
  .quick-scores {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
    margin-bottom: 4px;
  }
  .quick-score-btn {
    padding: 8px 18px;
    font-size: 15px;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    background: var(--surface2);
    border: 2px solid var(--border);
    border-radius: 24px;
    color: var(--text-dim);
    cursor: pointer;
    transition: all 0.2s;
    min-width: 52px;
    text-align: center;
  }
  .quick-score-btn:hover {
    border-color: var(--accent);
    color: var(--text);
    background: var(--accent-glow);
    transform: translateY(-1px);
  }
  .quick-score-btn.active {
    border-color: var(--accent);
    background: var(--accent);
    color: white;
    box-shadow: 0 2px 12px rgba(108,99,255,0.4);
  }
  .quick-score-btn.zero {
    border-color: var(--border);
  }
  .quick-score-btn.zero.active {
    background: var(--red);
    border-color: var(--red);
    box-shadow: 0 2px 12px rgba(248,113,113,0.4);
  }
  .quick-score-btn.full {
    border-color: var(--border);
  }
  .quick-score-btn.full.active {
    background: var(--green);
    border-color: var(--green);
    box-shadow: 0 2px 12px rgba(52,211,153,0.4);
  }

  /* ── Keyboard shortcut hints ────────────── */
  .shortcuts {
    text-align: center;
    margin-top: 16px;
    font-size: 11px;
    color: var(--text-muted);
  }
  kbd {
    padding: 2px 6px;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
  }
</style>
</head>
<body>

<div class="header">
  <h1>🔬 Instructor Blind Review</h1>
  <div class="progress-bar-container">
    <span class="stats-badge stats-done" id="doneCount">0 done</span>
    <div class="progress-bar">
      <div class="progress-fill" id="progressFill" style="width:0%"></div>
    </div>
    <span class="stats-badge stats-remaining" id="remainCount">0 left</span>
  </div>
</div>

<div class="saved-indicator" id="savedMsg">✓ Saved</div>

<div class="container" id="mainContent">
  <div class="card">
    <div class="card-header">
      <span class="question-id" id="qid">—</span>
      <div style="display:flex;gap:8px;align-items:center">
        <span class="max-score-badge" id="maxScore">Max: —</span>
        <span class="annotated-badge" id="annotatedBadge" style="display:none">✓ Annotated</span>
      </div>
    </div>
    <div class="section-label">Question</div>
    <div class="question-text" id="questionText">—</div>
    <div class="section-label">Student Answer (Kotlin)</div>
    <div class="student-answer" id="studentAnswer">—</div>
  </div>

  <div class="grading-card">
    <h3>📝 Your Assessment</h3>
    <div class="form-group">
      <label for="scoreInput">Instructor Score</label>
      <div class="score-input-wrapper">
        <input type="number" id="scoreInput" class="score-input" step="0.25" min="0" placeholder="—">
        <span class="score-range" id="scoreRange">0 – ?</span>
      </div>
      <div class="quick-scores" id="quickScores"></div>
      <div class="validation-msg" id="validationMsg">Score must be between 0 and the maximum.</div>
    </div>
    <div class="form-group">
      <label for="commentInput">Comment (optional)</label>
      <textarea id="commentInput" class="comment-input" placeholder="Note any observations about the answer..."></textarea>
    </div>
  </div>

  <div class="nav-bar">
    <button class="btn btn-secondary" id="prevBtn" onclick="navigate(-1)">← Previous</button>
    <div class="nav-center">
      <span id="recordNum">—</span>
    </div>
    <div style="display:flex;gap:8px">
      <button class="btn btn-save" id="saveBtn" onclick="saveAnnotation()">💾 Save</button>
      <button class="btn btn-primary" id="nextBtn" onclick="navigate(1)">Next →</button>
    </div>
  </div>
  <div class="shortcuts">
    <kbd>←</kbd> Previous &nbsp;|&nbsp; <kbd>→</kbd> Next &nbsp;|&nbsp; <kbd>Ctrl+S</kbd> Save
  </div>
</div>

<script>
let cases = [];
let annotations = {};
let currentIdx = 0;

async function init() {
  const [casesResp, annResp] = await Promise.all([
    fetch('/api/cases'),
    fetch('/api/annotations')
  ]);
  cases = await casesResp.json();
  annotations = await annResp.json();
  render();
}

function render() {
  if (cases.length === 0) return;
  const c = cases[currentIdx];
  const maxScore = c.max_score;

  document.getElementById('qid').textContent = c.question_id;
  document.getElementById('maxScore').textContent = 'Max: ' + maxScore + ' pts';
  document.getElementById('questionText').textContent = c.question_text;
  document.getElementById('studentAnswer').textContent = c.student_answer;
  document.getElementById('scoreRange').textContent = '0 – ' + maxScore;
  document.getElementById('scoreInput').max = maxScore;
  document.getElementById('recordNum').textContent = 
    'Record ' + (currentIdx + 1) + ' of ' + cases.length;

  // Generate quick score buttons (quarter increments of max_score)
  const qsContainer = document.getElementById('quickScores');
  qsContainer.innerHTML = '';
  const step = maxScore / 4;
  for (let v = 0; v <= maxScore; v = Math.round((v + step) * 100) / 100) {
    const btn = document.createElement('button');
    btn.className = 'quick-score-btn';
    if (v === 0) btn.classList.add('zero');
    if (v === maxScore) btn.classList.add('full');
    btn.textContent = v % 1 === 0 ? v.toFixed(0) : v;
    btn.onclick = () => selectQuickScore(v);
    qsContainer.appendChild(btn);
  }

  // Load existing annotation if present
  const key = currentIdx.toString();
  const ann = annotations[key];
  if (ann) {
    document.getElementById('scoreInput').value = ann.instructor_score;
    document.getElementById('commentInput').value = ann.instructor_comment || '';
    document.getElementById('annotatedBadge').style.display = 'inline';
    highlightQuickScore(ann.instructor_score);
  } else {
    document.getElementById('scoreInput').value = '';
    document.getElementById('commentInput').value = '';
    document.getElementById('annotatedBadge').style.display = 'none';
  }

  // Navigation
  document.getElementById('prevBtn').disabled = currentIdx === 0;
  document.getElementById('nextBtn').disabled = currentIdx === cases.length - 1;

  // Progress
  const done = Object.keys(annotations).length;
  const total = cases.length;
  document.getElementById('doneCount').textContent = done + ' done';
  document.getElementById('remainCount').textContent = (total - done) + ' left';
  document.getElementById('progressFill').style.width = 
    ((done / total) * 100).toFixed(1) + '%';

  // Hide validation
  document.getElementById('validationMsg').classList.remove('show');
  document.getElementById('scoreInput').classList.remove('invalid');

  // Check completion
  if (done === total) showCompletion();
}

function selectQuickScore(value) {
  document.getElementById('scoreInput').value = value;
  highlightQuickScore(value);
}

function highlightQuickScore(value) {
  const btns = document.querySelectorAll('.quick-score-btn');
  btns.forEach(btn => {
    const btnVal = parseFloat(btn.textContent);
    if (btnVal === value) {
      btn.classList.add('active');
    } else {
      btn.classList.remove('active');
    }
  });
}

async function navigate(dir) {
  // Auto-save on Next if a score is entered
  if (dir === 1) {
    const scoreVal = document.getElementById('scoreInput').value;
    if (scoreVal !== '') {
      await saveAnnotation(true);  // silent save
    }
  }
  const newIdx = currentIdx + dir;
  if (newIdx >= 0 && newIdx < cases.length) {
    currentIdx = newIdx;
    render();
    window.scrollTo(0, 0);
  }
}

async function saveAnnotation(silent) {
  const scoreInput = document.getElementById('scoreInput');
  const score = parseFloat(scoreInput.value);
  const maxScore = cases[currentIdx].max_score;

  if (isNaN(score) || score < 0 || score > maxScore) {
    if (!silent) {
      document.getElementById('validationMsg').classList.add('show');
      scoreInput.classList.add('invalid');
    }
    return;
  }

  const annotation = {
    index: currentIdx,
    question_id: cases[currentIdx].question_id,
    student_answer: cases[currentIdx].student_answer,
    max_score: maxScore,
    instructor_score: score,
    instructor_comment: document.getElementById('commentInput').value.trim(),
    timestamp: new Date().toISOString()
  };

  const resp = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(annotation)
  });

  if (resp.ok) {
    annotations[currentIdx.toString()] = annotation;
    showSavedMsg();
    render();
  }
}

function showSavedMsg() {
  const el = document.getElementById('savedMsg');
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 1500);
}

function showCompletion() {
  document.getElementById('mainContent').innerHTML = `
    <div class="card completion">
      <h2>🎉 All 123 Records Annotated!</h2>
      <p>Your annotations have been saved to<br>
      <code>data/human_review/instructor_annotations.json</code></p>
      <p style="margin-top:20px;color:var(--text-muted)">
        Run the alignment analysis:<br>
        <code>python scripts/_compute_alignment.py</code>
      </p>
    </div>`;
}

// Update highlight when score input changes manually
document.getElementById('scoreInput').addEventListener('input', (e) => {
  highlightQuickScore(parseFloat(e.target.value));
});

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'TEXTAREA') return; // Don't hijack arrows in comment
  if (e.key === 'ArrowLeft') navigate(-1);
  if (e.key === 'ArrowRight') navigate(1);
  if (e.ctrlKey && e.key === 's') { e.preventDefault(); saveAnnotation(); }
});

init();
</script>
</body>
</html>
"""


class ReviewHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Suppress default logging

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send_html(HTML_PAGE)

        elif self.path == "/api/cases":
            # Return cases WITHOUT model scores (blind review)
            with open(CASES_FILE, "r", encoding="utf-8") as f:
                cases = json.load(f)
            blind_cases = []
            for c in cases:
                blind_cases.append({
                    "question_id": c["question_id"],
                    "question_text": c["question_text"],
                    "max_score": c["max_score"],
                    "student_answer": c["student_answer"],
                })
            self._send_json(blind_cases)

        elif self.path == "/api/annotations":
            if ANNOTATIONS_FILE.exists():
                with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
                    annotations = json.load(f)
            else:
                annotations = {}
            self._send_json(annotations)

        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/save":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            annotation = json.loads(body)

            # Load existing annotations
            if ANNOTATIONS_FILE.exists():
                with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
                    annotations = json.load(f)
            else:
                annotations = {}

            # Save by index key
            key = str(annotation["index"])
            annotations[key] = annotation

            ANNOTATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(ANNOTATIONS_FILE, "w", encoding="utf-8") as f:
                json.dump(annotations, f, ensure_ascii=False, indent=2)

            self._send_json({"status": "ok"})
        else:
            self.send_error(404)


def main():
    print(f"Loading cases from: {CASES_FILE}")
    with open(CASES_FILE, "r", encoding="utf-8") as f:
        cases = json.load(f)
    print(f"  {len(cases)} cases loaded")

    if ANNOTATIONS_FILE.exists():
        with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
            ann = json.load(f)
        print(f"  {len(ann)} existing annotations found")

    with socketserver.TCPServer(("", PORT), ReviewHandler) as httpd:
        httpd.allow_reuse_address = True
        url = f"http://localhost:{PORT}"
        print(f"\n  Server running at {url}")
        print(f"  Press Ctrl+C to stop\n")
        webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
