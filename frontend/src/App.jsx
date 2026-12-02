import { useEffect, useState } from "react";
import Papa from "papaparse";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || `${window.location.protocol}//${window.location.hostname}:8000`;
const HISTORY_KEY = "cyberguard_prediction_history";

function readHistory() {
  try {
    const value = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    return Array.isArray(value) ? value : [];
  } catch {
    return [];
  }
}

function downloadFile(content, filename, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadCSV(history) {
  if (!history.length) return;
  const rows = history.map((item) => ({
    Date: item.date,
    File: item.filename,
    Prediction: item.prediction,
    Target: item.target,
    Confidence: item.confidence,
    Risk: item.risk_level,
    Message: item.message
  }));
  downloadFile(
    Papa.unparse(rows),
    "CyberGuard-AI-Prediction-History.csv",
    "text/csv;charset=utf-8;"
  );
}

function downloadJSON(history) {
  if (!history.length) return;
  downloadFile(
    JSON.stringify(history, null, 2),
    "CyberGuard-AI-Prediction-History.json",
    "application/json"
  );
}

function PageHeading({ title, subtitle, apiStatus, modelStatus }) {
  return (
    <div className="page-heading">
      <div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      <div className="status-group">
        <div className="api-status">
          <span className={`dot ${apiStatus === "Online" ? "online" : "offline"}`} />
          Backend: {apiStatus}
        </div>
        <div className="api-status model-status">
          <span className={`dot ${modelStatus === "Loaded" ? "online" : "offline"}`} />
          Model: {modelStatus}
        </div>
      </div>
    </div>
  );
}

function ResultCard({ item }) {
  const isAttack = Number(item.target) === 1;
  return (
    <div className={`result-card ${isAttack ? "attack" : "benign"}`}>
      <div className="result-top">
        <div>
          <span className="eyebrow">CLASSIFICATION RESULT</span>
          <h2>{item.prediction}</h2>
          <p>{item.message}</p>
        </div>
        <span className="result-symbol">{isAttack ? "!" : "✓"}</span>
      </div>
      <div className="result-details">
        <div><span>Target</span><strong>{item.target}</strong></div>
        <div><span>Confidence</span><strong>{item.confidence}%</strong></div>
        <div><span>Risk Level</span><strong>{item.risk_level}</strong></div>
      </div>
    </div>
  );
}

function App() {
  const [apiStatus, setApiStatus] = useState("Checking...");
  const [modelStatus, setModelStatus] = useState("Checking...");
  const [selectedFile, setSelectedFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [historySearch, setHistorySearch] = useState("");
  const [historyFilter, setHistoryFilter] = useState("ALL");
  const [features, setFeatures] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [activePage, setActivePage] = useState("Dashboard");
  const [history, setHistory] = useState(readHistory);
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("cyberguard_theme") || "dark";
    } catch {
      return "dark";
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem("cyberguard_theme", theme);
    } catch {
      // Theme still works for the current session if storage is unavailable.
    }
  }, [theme]);

  useEffect(() => {
    let mounted = true;
    const checkAPI = () => {
      fetch(`${API_URL}/health`)
        .then((response) => {
          if (!response.ok) throw new Error("API unavailable");
          return response.json();
        })
        .then((health) => {
          if (!mounted) return;
          setApiStatus("Online");
          setModelStatus(health?.model ? "Loaded" : "Unavailable");
        })
        .catch(() => {
          if (mounted) {
            setApiStatus("Offline");
            setModelStatus("Unavailable");
          }
        });
    };

    checkAPI();
    const interval = window.setInterval(checkAPI, 10000);
    return () => {
      mounted = false;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    } catch {
      setError("Browser storage is full. Export your history and clear old records.");
    }
  }, [history]);

  const processCSVFile = (file) => {
    if (!file) return;
    setSelectedFile(file);
    setFeatures(null);
    setResult(null);
    setError("");

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a CSV file.");
      return;
    }

    Papa.parse(file, {
      header: true,
      preview: 1,
      skipEmptyLines: true,
      transformHeader: (header) => header.trim(),
      complete: (parsed) => {
        if (parsed.errors?.length && !parsed.data?.length) {
          setError("Unable to parse this CSV file.");
          return;
        }
        if (!parsed.data?.length) {
          setError("No data found in the CSV file.");
          return;
        }

        const row = parsed.data[0];
        const numericFeatures = {};
        Object.entries(row).forEach(([key, value]) => {
          if (["Label", "Target", ""].includes(key)) return;
          if (value === null || value === undefined || String(value).trim() === "") return;
          const number = Number(value);
          if (Number.isFinite(number)) numericFeatures[key] = number;
        });

        if (Object.keys(numericFeatures).length !== 78) {
          setError(`Expected 78 numeric features, but found ${Object.keys(numericFeatures).length}. Please upload a compatible processed CIC-IDS2017 CSV file.`);
          return;
        }
        setFeatures(numericFeatures);
      },
      error: () => setError("Unable to read the CSV file.")
    });
  };

  const handleFileChange = (event) => processCSVFile(event.target.files?.[0]);

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    processCSVFile(event.dataTransfer.files?.[0]);
  };

  const analyzeTraffic = async () => {
    if (!features) {
      setError("Please upload a valid CSV file first.");
      return;
    }
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features })
      });
      const data = await response.json();

      if (!response.ok) {
        const detail = typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail || "Prediction failed.");
        throw new Error(detail);
      }

      setResult(data);
      const savedRecord = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        date: new Date().toLocaleString(),
        filename: selectedFile?.name || "Unknown file",
        prediction: data.prediction,
        target: Number(data.target),
        confidence: data.confidence,
        risk_level: data.risk_level,
        message: data.message
      };
      setHistory((previous) => [savedRecord, ...previous]);
    } catch (err) {
      setError(err.message || "Unable to connect to the backend.");
    } finally {
      setLoading(false);
    }
  };

  const clearHistory = () => {
    if (window.confirm("Are you sure you want to delete all saved prediction history?")) {
      setHistory([]);
    }
  };

  const navItems = [
    { name: "Dashboard", icon: "▦" },
    { name: "Analyze Traffic", icon: "⌁" },
    { name: "Prediction History", icon: "◷" },
    { name: "Reports & Downloads", icon: "⇩" },
    { name: "Model Performance", icon: "▥" },
    { name: "System Architecture", icon: "⌘" },
    { name: "About Project", icon: "ⓘ" }
  ];

  const benignCount = history.filter((item) => Number(item.target) === 0).length;
  const attackCount = history.filter((item) => Number(item.target) === 1).length;
  const totalPredictions = history.length;
  const benignPercentage = totalPredictions ? (benignCount / totalPredictions) * 100 : 0;
  const attackPercentage = totalPredictions ? (attackCount / totalPredictions) * 100 : 0;
  const riskCounts = {
    LOW: history.filter((item) => item.risk_level === "LOW").length,
    MEDIUM: history.filter((item) => item.risk_level === "MEDIUM").length,
    HIGH: history.filter((item) => item.risk_level === "HIGH").length
  };

  const filteredHistory = history.filter((item) => {
    const matchesFilter = historyFilter === "ALL" ||
      (historyFilter === "ATTACK" ? Number(item.target) === 1 : Number(item.target) === 0);
    const searchText = `${item.filename} ${item.prediction} ${item.risk_level} ${item.date}`.toLowerCase();
    return matchesFilter && searchText.includes(historySearch.toLowerCase().trim());
  });

  const heading = (title, subtitle) => (
    <PageHeading title={title} subtitle={subtitle} apiStatus={apiStatus} modelStatus={modelStatus} />
  );

  return (
    <div className={`app ${theme}-theme`} data-theme={theme}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">C</div>
          <div>
            <h2>CyberGuard<span>-AI</span></h2>
            <small>NETWORK SECURITY</small>
          </div>
        </div>

        <div className="nav-label">MAIN MENU</div>
        <nav>
          {navItems.map((item) => (
            <button
              key={item.name}
              className={`nav-link ${activePage === item.name ? "active" : ""}`}
              onClick={() => {
                setActivePage(item.name);
                setError("");
              }}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.name}
              {item.name === "Prediction History" && history.length > 0 && (
                <span className="nav-count">{history.length}</span>
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span className={`dot ${apiStatus === "Online" ? "online" : "offline"}`} />
            <span>Backend {apiStatus} · Model {modelStatus}</span>
          </div>
          <p>Machine Learning System</p>
          <small>M.Tech Computer Science · 2026</small>
        </div>
      </aside>

      <main className="main-content">
        <div className="theme-toolbar">
          <span className="theme-label">Appearance</span>
          <button
            type="button"
            className="theme-toggle"
            onClick={() => setTheme((current) => current === "dark" ? "light" : "dark")}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            <span className="theme-toggle-icon">{theme === "dark" ? "☀" : "☾"}</span>
            {theme === "dark" ? "Light Mode" : "Dark Mode"}
          </button>
        </div>
        {activePage === "Dashboard" && (
          <>
            {heading("Dashboard Overview", "Welcome to your intelligent network intrusion detection system.")}

            <section className="welcome">
              <div>
                <span className="eyebrow">AI-POWERED NETWORK SECURITY</span>
                <h2>Protecting Networks with Intelligence.</h2>
                <p>
                  Analyze network traffic and identify potentially malicious activity
                  using the XGBoost machine learning model.
                </p>
                <button className="primary-button" onClick={() => setActivePage("Analyze Traffic")}>
                  Start Traffic Analysis <span>→</span>
                </button>
              </div>
              <div className="welcome-shield">⬡</div>
            </section>

            <section className="stats">
              <div className="stat-card">
                <div className="stat-icon blue">◈</div>
                <span>ML Algorithm</span><h2>XGBoost</h2><p>Trained classification model</p>
              </div>
              <div className="stat-card">
                <div className="stat-icon cyan">▤</div>
                <span>Input Features</span><h2>78</h2><p>Network traffic attributes</p>
              </div>
              <div className="stat-card">
                <div className="stat-icon green">✓</div>
                <span>Normal Predictions</span><h2>{benignCount}</h2><p>Saved BENIGN results</p>
              </div>
              <div className="stat-card">
                <div className="stat-icon red">!</div>
                <span>Attack Predictions</span><h2>{attackCount}</h2><p>Saved ATTACK results</p>
              </div>
            </section>

            <section className="stats analytics-extra">
              <div className="stat-card"><span>Total Predictions</span><h2>{totalPredictions}</h2><p>Saved browser records</p></div>
              <div className="stat-card"><span>Attack Percentage</span><h2>{attackPercentage.toFixed(1)}%</h2><p>Of saved predictions</p></div>
            </section>

            <section className="panel system-status-panel">
              <div className="panel-heading">
                <div><h2>System & API Status</h2><p>Automatically refreshed every 10 seconds.</p></div>
                <span className={`status-pill ${apiStatus === "Online" ? "safe" : "danger"}`}>{apiStatus}</span>
              </div>
              <div className="system-status-grid">
                <div><span>Backend API</span><strong className={apiStatus === "Online" ? "green-text" : "red-text"}>{apiStatus}</strong></div>
                <div><span>ML Model</span><strong className={modelStatus === "Loaded" ? "green-text" : "red-text"}>{modelStatus}</strong></div>
                <div><span>Algorithm</span><strong>XGBoost</strong></div>
                <div><span>Input Features</span><strong>78</strong></div>
              </div>
            </section>

            <section className="chart-grid">
              <div className="panel chart-panel">
                <h2>Traffic Classification</h2>
                <p>Distribution of saved predictions</p>
                <div className="chart-row">
                  <span>BENIGN</span>
                  <div className="chart-track"><div className="chart-bar benign-bar" style={{ width: `${benignPercentage}%` }} /></div>
                  <strong>{benignCount}</strong>
                </div>
                <div className="chart-row">
                  <span>ATTACK</span>
                  <div className="chart-track"><div className="chart-bar attack-bar" style={{ width: `${attackPercentage}%` }} /></div>
                  <strong>{attackCount}</strong>
                </div>
                <p className="chart-footnote">Based on {totalPredictions} saved prediction records.</p>
              </div>

              <div className="panel chart-panel">
                <h2>Risk Distribution</h2>
                <p>Risk levels from saved predictions</p>
                {["LOW", "MEDIUM", "HIGH"].map((risk) => {
                  const count = riskCounts[risk];
                  const percentage = totalPredictions ? (count / totalPredictions) * 100 : 0;
                  return (
                    <div className="chart-row" key={risk}>
                      <span>{risk}</span>
                      <div className="chart-track">
                        <div className={`chart-bar ${risk.toLowerCase()}-bar`} style={{ width: `${percentage}%` }} />
                      </div>
                      <strong>{count}</strong>
                    </div>
                  );
                })}
                <p className="chart-footnote">Risk distribution updates after each prediction.</p>
              </div>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div><h2>Recent Predictions</h2><p>Your latest saved network traffic analysis results.</p></div>
                <button className="text-button" onClick={() => setActivePage("Prediction History")}>View all →</button>
              </div>
              {history.length === 0 ? (
                <div className="empty-state">
                  <div>◷</div><h3>No predictions yet</h3>
                  <p>Upload a CSV file to perform your first analysis.</p>
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead><tr><th>Date</th><th>File</th><th>Prediction</th><th>Confidence</th><th>Risk</th></tr></thead>
                    <tbody>
                      {history.slice(0, 5).map((item) => (
                        <tr key={item.id}>
                          <td>{item.date}</td><td className="filename-cell">{item.filename}</td>
                          <td><span className={`status-pill ${Number(item.target) === 1 ? "danger" : "safe"}`}>{item.prediction}</span></td>
                          <td>{item.confidence}%</td><td>{item.risk_level}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}

        {activePage === "Analyze Traffic" && (
          <>
            {heading("Network Traffic Analysis", "Upload a compatible network traffic CSV file for classification.")}
            <section className="panel">
              <div className="panel-heading">
                <div><h2>Upload Network Traffic</h2><p>Use a cleaned CIC-IDS2017 CSV containing 78 numerical features.</p></div>
                <span className="small-tag">XGBoost Model</span>
              </div>
              <div
                className={`upload-box ${isDragging ? "drag-active" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setIsDragging(true); }}
                onDragLeave={(event) => { event.preventDefault(); setIsDragging(false); }}
                onDrop={handleDrop}
              >
                <div className="upload-icon">⇧</div>
                <h3>Drag & drop your CSV file</h3>
                <p>Drop a compatible file here, or browse from your device.</p>
                <label className="upload-button">
                  Browse CSV File
                  <input type="file" accept=".csv,text/csv" onChange={handleFileChange} hidden />
                </label>

                {selectedFile && (
                  <div className="file-info">
                    <span>▤</span>
                    <div>
                      <strong>{selectedFile.name}</strong>
                      <small>{features ? "78 numeric features loaded successfully" : "Reading file or awaiting validation..."}</small>
                    </div>
                    <span className="file-check">{features ? "✓" : "…"}</span>
                  </div>
                )}

                <button className="primary-button analyze-button" onClick={analyzeTraffic} disabled={!features || loading || apiStatus !== "Online"}>
                  {loading ? "Analyzing traffic..." : "Run Threat Detection →"}
                </button>
                <p className="note">CSV only · 78 numeric features required · This prototype analyzes the first data row.</p>
              </div>
            </section>

            {error && <div className="error-message">⚠ {error}</div>}

            {result && (
              <section className="panel">
                <div className="panel-heading">
                  <div><h2>Analysis Result</h2><p>The model has completed the traffic classification.</p></div>
                  <span className="small-tag">Analysis Complete</span>
                </div>
                <ResultCard item={result} />
                <p className="saved-note">✓ This prediction has been saved to your local prediction history.</p>
                <button className="secondary-button" onClick={() => setActivePage("Prediction History")}>View Prediction History →</button>
              </section>
            )}
          </>
        )}

        {activePage === "Prediction History" && (
          <>
            {heading("Prediction History", "Review previously tested network traffic records.")}
            <section className="stats history-stats">
              <div className="stat-card"><span>Total Saved Tests</span><h2>{history.length}</h2></div>
              <div className="stat-card"><span>BENIGN Results</span><h2 className="green-text">{benignCount}</h2></div>
              <div className="stat-card"><span>ATTACK Results</span><h2 className="red-text">{attackCount}</h2></div>
            </section>
            <section className="panel">
              <div className="panel-heading">
                <div><h2>Saved Analysis Records</h2><p>Results are saved in this browser on this computer.</p></div>
                <button className="secondary-button" onClick={() => downloadCSV(history)} disabled={!history.length}>↓ Export CSV</button>
              </div>
              {history.length > 0 && (
                <div className="history-tools">
                  <input
                    type="search"
                    value={historySearch}
                    onChange={(event) => setHistorySearch(event.target.value)}
                    placeholder="Search filename, prediction, risk or date..."
                    aria-label="Search prediction history"
                  />
                  <select value={historyFilter} onChange={(event) => setHistoryFilter(event.target.value)} aria-label="Filter predictions">
                    <option value="ALL">All predictions</option>
                    <option value="BENIGN">BENIGN only</option>
                    <option value="ATTACK">ATTACK only</option>
                  </select>
                </div>
              )}
              {history.length === 0 ? (
                <div className="empty-state">
                  <div>◷</div><h3>Your history is empty</h3><p>Completed predictions will automatically appear here.</p>
                  <button className="primary-button" onClick={() => setActivePage("Analyze Traffic")}>Analyze Traffic</button>
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead><tr><th>Date</th><th>Filename</th><th>Prediction</th><th>Confidence</th><th>Risk</th><th>Download</th></tr></thead>
                    <tbody>
                      {filteredHistory.map((item) => (
                        <tr key={item.id}>
                          <td>{item.date}</td><td className="filename-cell">{item.filename}</td>
                          <td><span className={`status-pill ${Number(item.target) === 1 ? "danger" : "safe"}`}>{item.prediction}</span></td>
                          <td>{item.confidence}%</td><td>{item.risk_level}</td>
                          <td>
                            <button className="icon-button" title="Download this result" onClick={() => downloadFile(JSON.stringify(item, null, 2), `CyberGuard-${item.prediction}-${item.id}.json`, "application/json")}>↓ JSON</button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {filteredHistory.length === 0 && <p className="no-filter-results">No records match your search or filter.</p>}
                </div>
              )}
              {history.length > 0 && (
                <div className="history-footer">
                  <span>Showing {filteredHistory.length} of {history.length} saved prediction(s)</span>
                  <button className="danger-text-button" onClick={clearHistory}>Clear History</button>
                </div>
              )}
            </section>
          </>
        )}

        {activePage === "Reports & Downloads" && (
          <>
            {heading("Reports & Downloads", "Export your saved network traffic prediction results.")}
            <section className="report-grid">
              <div className="report-card">
                <div className="report-icon">▤</div><h3>CSV Report</h3>
                <p>Download all saved predictions in spreadsheet-compatible CSV format.</p>
                <div className="report-meta">{history.length} saved records</div>
                <button className="primary-button" disabled={!history.length} onClick={() => downloadCSV(history)}>↓ Download CSV</button>
              </div>
              <div className="report-card">
                <div className="report-icon">{"{}"}</div><h3>JSON Report</h3>
                <p>Download all prediction records with their complete result information in JSON format.</p>
                <div className="report-meta">{history.length} saved records</div>
                <button className="primary-button" disabled={!history.length} onClick={() => downloadJSON(history)}>↓ Download JSON</button>
              </div>
            </section>
            <section className="panel">
              <h2>Report Information</h2>
              <p className="report-description">
                Reports include the analysis date, uploaded filename, predicted class, target value,
                confidence, risk level and prediction message. Only saved results are included.
              </p>
              {!history.length && <div className="empty-state compact">No saved results available. Analyze a CSV file first.</div>}
            </section>
          </>
        )}

        {activePage === "Model Performance" && (
          <>
            {heading("Model Performance", "Comparison and evaluation of machine learning algorithms.")}
            <section className="stats">
              <div className="stat-card"><span>Selected Algorithm</span><h2>XGBoost</h2><p>Main prediction model</p></div>
              <div className="stat-card"><span>Input Features</span><h2>78</h2><p>Network traffic attributes</p></div>
              <div className="stat-card"><span>Classification</span><h2>Binary</h2><p>BENIGN / ATTACK</p></div>
              <div className="stat-card"><span>Dataset</span><h2>CIC-IDS2017</h2><p>Network traffic dataset</p></div>
            </section>

            <section className="panel">
              <h2>Algorithm Comparison</h2>
              <p className="report-description">Results from the project's stratified random train-test evaluation.</p>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Algorithm</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1 Score</th><th>ROC-AUC</th></tr></thead>
                  <tbody>
                    <tr><td>Logistic Regression</td><td>91.30%</td><td>70.54%</td><td>95.91%</td><td>81.29%</td><td>97.81%</td></tr>
                    <tr><td>Decision Tree</td><td>99.76%</td><td>99.08%</td><td>99.72%</td><td>99.40%</td><td>99.77%</td></tr>
                    <tr><td>Random Forest</td><td>99.87%</td><td>99.56%</td><td>99.79%</td><td>99.67%</td><td>99.99%</td></tr>
                    <tr className="highlight-row"><td><strong>XGBoost (Selected)</strong></td><td>99.91%</td><td>99.66%</td><td>99.90%</td><td>99.78%</td><td>99.9955%</td></tr>
                  </tbody>
                </table>
              </div>
              <p className="chart-footnote">These are random stratified split results. They should not be interpreted as performance on unseen attack families.</p>
            </section>

            <section className="panel">
              <h2>Unseen-Day Evaluation</h2>
              <p className="report-description">
                An additional experiment trained the model using Monday to Thursday records
                and evaluated it on Friday records, containing attack families not present in training.
              </p>
              <div className="evaluation-grid">
                <div><span>Accuracy</span><strong>62.61%</strong></div>
                <div><span>Precision</span><strong>99.74%</strong></div>
                <div><span>Recall</span><strong>9.01%</strong></div>
                <div><span>F1 Score</span><strong>0.1653</strong></div>
              </div>
              <div className="evaluation-warning">
                <strong>Important finding</strong>
                <p>
                  The model showed a significant reduction in attack detection on Friday's unseen
                  attack families. This indicates a generalization challenge caused by differences
                  in traffic patterns and attack distributions.
                </p>
              </div>
            </section>

            <section className="panel">
              <h2>Performance Interpretation</h2>
              <p className="report-description">
                XGBoost achieved the highest accuracy in the stratified random evaluation.
                However, the unseen-day experiment demonstrated that random-split performance
                does not guarantee detection of previously unseen attack patterns. Both results
                are reported to provide an honest assessment of the system.
              </p>
            </section>
          </>
        )}

        {activePage === "System Architecture" && (
          <>
            {heading("System Architecture", "Workflow and components of the CyberGuard-AI intrusion detection system.")}
            <section className="panel architecture-panel">
              <h2>System Workflow</h2>
              <p className="report-description">The following architecture illustrates how network traffic records are processed and classified.</p>
              <div className="architecture-flow">
                {[
                  ["01", "CIC-IDS2017 Dataset", "Network traffic records"],
                  ["02", "Data Preprocessing", "Cleaning and handling missing values"],
                  ["03", "Feature Processing", "78 numerical network features"],
                  ["04", "XGBoost Classifier", "Machine learning prediction"],
                  ["05", "FastAPI Backend", "Prediction API and response"],
                  ["06", "React Dashboard", "Display BENIGN or ATTACK result"]
                ].map(([number, title, description], index, array) => (
                  <div key={number}>
                    <div className="architecture-node">
                      <span>{number}</span><h3>{title}</h3><p>{description}</p>
                    </div>
                    {index < array.length - 1 && <div className="architecture-arrow">↓</div>}
                  </div>
                ))}
              </div>
            </section>
            <section className="panel">
              <h2>Technology Components</h2>
              <div className="tech-grid">
                <div><strong>Python</strong><span>Machine learning development</span></div>
                <div><strong>Pandas & NumPy</strong><span>Data processing</span></div>
                <div><strong>XGBoost</strong><span>Classification algorithm</span></div>
                <div><strong>FastAPI</strong><span>Backend REST API</span></div>
                <div><strong>React</strong><span>Frontend dashboard</span></div>
                <div><strong>Joblib</strong><span>Model serialization and loading</span></div>
              </div>
            </section>
          </>
        )}

        {activePage === "About Project" && (
          <>
            {heading("About CyberGuard-AI", "Project overview, technologies and machine learning information.")}
            <section className="about-hero">
              <div className="about-logo">C</div>
              <div>
                <span className="eyebrow">M.TECH COMPUTER SCIENCE PROJECT · 2026</span>
                <h2>CyberGuard-AI</h2>
                <p>Intelligent Network Intrusion Detection System Using Artificial Intelligence and Machine Learning.</p>
              </div>
            </section>
            <section className="panel">
              <h2>Project Objective</h2>
              <p className="report-description">
                CyberGuard-AI is a network traffic classification prototype developed to identify
                normal and potentially malicious network traffic using machine learning techniques.
                It uses network-flow features to classify records as BENIGN or ATTACK.
              </p>
            </section>
            <section className="panel">
              <h2>Technology Stack</h2>
              <div className="tech-grid">
                <div><strong>Python</strong><span>Backend language</span></div>
                <div><strong>FastAPI</strong><span>REST API framework</span></div>
                <div><strong>XGBoost</strong><span>Main ML classifier</span></div>
                <div><strong>React</strong><span>Frontend interface</span></div>
                <div><strong>Scikit-learn</strong><span>ML utilities and comparison</span></div>
                <div><strong>CIC-IDS2017</strong><span>Network traffic dataset</span></div>
              </div>
            </section>
            <section className="panel">
              <h2>Machine Learning Algorithms</h2>
              <div className="algorithm-list">
                <div>Logistic Regression <span>Model comparison</span></div>
                <div>Decision Tree <span>Model comparison</span></div>
                <div>Random Forest <span>Model comparison</span></div>
                <div>XGBoost <span className="selected-model">Main prediction model</span></div>
              </div>
              <p className="report-description">
                The model uses 78 numerical network traffic features. Its output is a binary
                classification: BENIGN (0) or ATTACK (1).
              </p>
            </section>
            <section className="panel limitation-panel">
              <h2>Current System Scope</h2>
              <p>
                This version analyzes uploaded CSV network-flow records and processes the first
                row of each file. It does not capture live packets or automatically block network attacks.
              </p>
            </section>
          </>
        )}

        {error && activePage !== "Analyze Traffic" && <div className="error-message">⚠ {error}</div>}

        <footer className="app-footer">
  <div className="footer-links">
    <a href="#terms">Terms & Conditions</a>
    <a href="#privacy">Privacy Policy</a>
  </div>

  <p>© 2026 Supreet Vajjaramatti. All Rights Reserved.</p>
</footer>
      </main>
    </div>
  );
}

export default App;
