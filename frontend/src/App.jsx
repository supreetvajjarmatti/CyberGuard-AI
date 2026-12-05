import { useEffect, useState } from "react";
import Papa from "papaparse";
import "./App.css";

const API_URL =
  import.meta.env.VITE_API_URL ||
  `${window.location.protocol}//${window.location.hostname}:8000`;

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
    Target: item.target ?? "",
    Confidence: item.confidence ?? "",
    Risk: item.risk_level,
    TotalRecords: item.total_records ?? 1,
    BENIGNCount:
      item.benign_count ?? (Number(item.target) === 0 ? 1 : 0),
    ATTACKCount:
      item.attack_count ?? (Number(item.target) === 1 ? 1 : 0),
    SkippedRows: item.skipped_rows ?? 0,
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

function PageHeading({ title, subtitle, apiStatus }) {
  return (
    <div className="page-heading">
      <div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>

      <div className="api-status">
        <span
          className={`dot ${
            apiStatus === "Online" ? "online" : "offline"
          }`}
        />
        API: {apiStatus}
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

        <span className="result-symbol">
          {isAttack ? "!" : "✓"}
        </span>
      </div>

      <div className="result-details">
        <div>
          <span>Target</span>
          <strong>{item.target}</strong>
        </div>
        <div>
          <span>Confidence</span>
          <strong>{item.confidence}%</strong>
        </div>
        <div>
          <span>Risk Level</span>
          <strong>{item.risk_level}</strong>
        </div>
      </div>
    </div>
  );
}

function App() {
  const [apiStatus, setApiStatus] = useState("Checking...");
  const [selectedFile, setSelectedFile] = useState(null);
  const [records, setRecords] = useState([]);
  const [skippedRows, setSkippedRows] = useState(0);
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
      // Theme still works for the current session.
    }
  }, [theme]);

  useEffect(() => {
    let mounted = true;

    const checkAPI = () => {
      fetch(`${API_URL}/health`)
        .then((response) => {
          if (!response.ok) {
            throw new Error("API unavailable");
          }
          return response.json();
        })
        .then(() => {
          if (mounted) setApiStatus("Online");
        })
        .catch(() => {
          if (mounted) setApiStatus("Offline");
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
      setError(
        "Browser storage is full. Export your history and clear old records."
      );
    }
  }, [history]);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];

    if (!file) return;

    setSelectedFile(file);
    setRecords([]);
    setSkippedRows(0);
    setResult(null);
    setError("");

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a CSV file.");
      return;
    }

    Papa.parse(file, {
      header: true,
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

        const validRecords = [];
        let invalidRows = 0;

        parsed.data.forEach((row) => {
          const numericFeatures = {};
          let rowIsValid = true;

          Object.entries(row).forEach(([key, value]) => {
            if (["Label", "Target", ""].includes(key)) return;

            if (
              value === null ||
              value === undefined ||
              String(value).trim() === ""
            ) {
              rowIsValid = false;
              return;
            }

            const number = Number(value);

            if (Number.isFinite(number)) {
              numericFeatures[key] = number;
            } else {
              rowIsValid = false;
            }
          });

          if (
            rowIsValid &&
            Object.keys(numericFeatures).length === 78
          ) {
            validRecords.push(numericFeatures);
          } else {
            invalidRows += 1;
          }
        });

        setSkippedRows(invalidRows);

        if (!validRecords.length) {
          setError(
            "No valid records found. Please upload a compatible processed CIC-IDS2017 CSV containing 78 numeric features in each row."
          );
          return;
        }

        setRecords(validRecords);
      },

      error: () => {
        setError("Unable to read the CSV file.");
      }
    });
  };

  const analyzeTraffic = async () => {
    console.log("Total records:", records.length);
console.log("First record:", records[0]);
console.log("Feature count:", Object.keys(records[0] || {}).length);
console.log("Feature names:", Object.keys(records[0] || {}));
    if (!records.length) {
      setError("Please upload a valid CSV file first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/predict/batch`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ records })
      });

      const data = await response.json();

      if (!response.ok) {
        const detail =
          typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail || "Batch prediction failed.");

        throw new Error(detail);
      }

      setResult(data);

      const savedRecord = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        date: new Date().toLocaleString(),
        filename: selectedFile?.name || "Unknown file",
        prediction: "BATCH",
        target: null,
        confidence: null,
        risk_level: "SUMMARY",
        message: `Batch analysis completed for ${data.total_records} records.`,
        total_records: data.total_records,
        benign_count: data.benign_count,
        attack_count: data.attack_count,
        skipped_rows: skippedRows
      };

      setHistory((previous) => [savedRecord, ...previous]);
    } catch (err) {
      setError(
        err.message || "Unable to connect to the backend."
      );
    } finally {
      setLoading(false);
    }
  };

  const clearHistory = () => {
    if (
      window.confirm(
        "Are you sure you want to delete all saved prediction history?"
      )
    ) {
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

  const benignCount = history.reduce(
    (total, item) =>
      total +
      (Number.isFinite(Number(item.benign_count))
        ? Number(item.benign_count)
        : Number(item.target) === 0
          ? 1
          : 0),
    0
  );

  const attackCount = history.reduce(
    (total, item) =>
      total +
      (Number.isFinite(Number(item.attack_count))
        ? Number(item.attack_count)
        : Number(item.target) === 1
          ? 1
          : 0),
    0
  );

  const totalPredictions = history.reduce(
    (total, item) =>
      total +
      (Number.isFinite(Number(item.total_records))
        ? Number(item.total_records)
        : 1),
    0
  );

  const benignPercentage = totalPredictions
    ? (benignCount / totalPredictions) * 100
    : 0;

  const attackPercentage = totalPredictions
    ? (attackCount / totalPredictions) * 100
    : 0;

  // Most recent batch analysis for the Dashboard.
  const latestBatch = history.find(
    (item) => item.prediction === "BATCH"
  );

  const totalSkippedRows = history.reduce(
    (total, item) =>
      total + Number(item.skipped_rows || 0),
    0
  );

  const latestBenignPercentage =
    latestBatch?.total_records > 0
      ? (latestBatch.benign_count / latestBatch.total_records) * 100
      : 0;

  const latestAttackPercentage =
    latestBatch?.total_records > 0
      ? (latestBatch.attack_count / latestBatch.total_records) * 100
      : 0;

  const heading = (title, subtitle) => (
    <PageHeading
      title={title}
      subtitle={subtitle}
      apiStatus={apiStatus}
    />
  );

  return (
    <div className={`app ${theme}-theme`} data-theme={theme}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">C</div>
          <div>
            <h2>
              CyberGuard<span>-AI</span>
            </h2>
            <small>NETWORK SECURITY</small>
          </div>
        </div>

        <div className="nav-label">MAIN MENU</div>

        <nav>
          {navItems.map((item) => (
            <button
              key={item.name}
              className={`nav-link ${
                activePage === item.name ? "active" : ""
              }`}
              onClick={() => {
                setActivePage(item.name);
                setError("");
              }}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.name}

              {item.name === "Prediction History" &&
                history.length > 0 && (
                  <span className="nav-count">
                    {history.length}
                  </span>
                )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span
              className={`dot ${
                apiStatus === "Online" ? "online" : "offline"
              }`}
            />
            <span>Backend {apiStatus}</span>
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
            onClick={() =>
              setTheme((current) =>
                current === "dark" ? "light" : "dark"
              )
            }
            aria-label={`Switch to ${
              theme === "dark" ? "light" : "dark"
            } mode`}
            title={`Switch to ${
              theme === "dark" ? "light" : "dark"
            } mode`}
          >
            <span className="theme-toggle-icon">
              {theme === "dark" ? "☀" : "☾"}
            </span>
            {theme === "dark" ? "Light Mode" : "Dark Mode"}
          </button>
        </div>

        {/* DASHBOARD */}
        {activePage === "Dashboard" && (
          <>
            {heading(
              "Dashboard Overview",
              "Welcome to your intelligent network intrusion detection system."
            )}

            <section className="welcome">
              <div>
                <span className="eyebrow">
                  AI-POWERED NETWORK SECURITY
                </span>

                <h2>Protecting Networks with Intelligence.</h2>

                <p>
                  Analyze network traffic and identify potentially
                  malicious activity using the XGBoost machine learning
                  model.
                </p>

                <button
                  className="primary-button"
                  onClick={() => setActivePage("Analyze Traffic")}
                >
                  Start Traffic Analysis <span>→</span>
                </button>
              </div>

              <div className="welcome-shield">⬡</div>
            </section>

            <section className="stats">
              <div className="stat-card">
                <div className="stat-icon blue">◈</div>
                <span>ML Algorithm</span>
                <h2>XGBoost</h2>
                <p>Trained classification model</p>
              </div>

              <div className="stat-card">
                <div className="stat-icon cyan">▤</div>
                <span>Input Features</span>
                <h2>78</h2>
                <p>Network traffic attributes</p>
              </div>

              <div className="stat-card">
                <div className="stat-icon green">✓</div>
                <span>Normal Predictions</span>
                <h2>{benignCount}</h2>
                <p>Saved BENIGN results</p>
              </div>

              <div className="stat-card">
                <div className="stat-icon red">!</div>
                <span>Attack Predictions</span>
                <h2>{attackCount}</h2>
                <p>Saved ATTACK results</p>
              </div>
            </section>

            <section className="chart-grid">
              <div className="panel chart-panel">
                <h2>Traffic Classification</h2>
                <p>Distribution of saved predictions</p>

                <div className="chart-row">
                  <span>BENIGN</span>
                  <div className="chart-track">
                    <div
                      className="chart-bar benign-bar"
                      style={{ width: `${benignPercentage}%` }}
                    />
                  </div>
                  <strong>{benignCount.toLocaleString()}</strong>
                </div>

                <div className="chart-row">
                  <span>ATTACK</span>
                  <div className="chart-track">
                    <div
                      className="chart-bar attack-bar"
                      style={{ width: `${attackPercentage}%` }}
                    />
                  </div>
                  <strong>{attackCount.toLocaleString()}</strong>
                </div>

                <p className="chart-footnote">
                  Based on {totalPredictions.toLocaleString()} saved
                  prediction records.
                </p>
              </div>

              {/* REPLACED RISK DISTRIBUTION WITH LATEST BATCH ANALYSIS */}
              <div className="panel chart-panel">
                <h2>Latest Batch Analysis</h2>
                <p>Most recent CSV analysis summary</p>

                {latestBatch ? (
                  <>
                    <div className="chart-row">
                      <span>BENIGN</span>

                      <div className="chart-track">
                        <div
                          className="chart-bar benign-bar"
                          style={{
                            width: `${latestBenignPercentage}%`
                          }}
                        />
                      </div>

                      <strong>
                        {Number(
                          latestBatch.benign_count || 0
                        ).toLocaleString()}
                      </strong>
                    </div>

                    <div className="chart-row">
                      <span>ATTACK</span>

                      <div className="chart-track">
                        <div
                          className="chart-bar attack-bar"
                          style={{
                            width: `${latestAttackPercentage}%`
                          }}
                        />
                      </div>

                      <strong>
                        {Number(
                          latestBatch.attack_count || 0
                        ).toLocaleString()}
                      </strong>
                    </div>

                    <p className="chart-footnote">
                      File: {latestBatch.filename}
                    </p>

                    <p className="chart-footnote">
                      Total records:{" "}
                      {Number(
                        latestBatch.total_records || 0
                      ).toLocaleString()}
                    </p>

                    <p className="chart-footnote">
                      Date: {latestBatch.date}
                    </p>
                  </>
                ) : (
                  <div className="empty-state compact">
                    <p>
                      No batch analysis has been completed yet.
                    </p>
                  </div>
                )}

                <p className="chart-footnote">
                  Skipped rows across history:{" "}
                  {totalSkippedRows.toLocaleString()}
                </p>
              </div>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Recent Predictions</h2>
                  <p>
                    Your latest saved network traffic analysis results.
                  </p>
                </div>

                <button
                  className="text-button"
                  onClick={() =>
                    setActivePage("Prediction History")
                  }
                >
                  View all →
                </button>
              </div>

              {history.length === 0 ? (
                <div className="empty-state">
                  <div>◷</div>
                  <h3>No predictions yet</h3>
                  <p>
                    Upload a CSV file to perform your first analysis.
                  </p>
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Date</th>
                        <th>File</th>
                        <th>Prediction</th>
                        <th>Confidence</th>
                        <th>Risk</th>
                      </tr>
                    </thead>

                    <tbody>
                      {history.slice(0, 5).map((item) => (
                        <tr key={item.id}>
                          <td>{item.date}</td>
                          <td className="filename-cell">
                            {item.filename}
                          </td>

                          <td>
                            {item.prediction === "BATCH" ? (
                              `Batch: ${item.benign_count} BENIGN / ${item.attack_count} ATTACK`
                            ) : (
                              <span
                                className={`status-pill ${
                                  Number(item.target) === 1
                                    ? "danger"
                                    : "safe"
                                }`}
                              >
                                {item.prediction}
                              </span>
                            )}
                          </td>

                          <td>
                            {item.prediction === "BATCH"
                              ? `${item.total_records} records`
                              : `${item.confidence}%`}
                          </td>

                          <td>{item.risk_level}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}

        {/* ANALYZE TRAFFIC */}
        {activePage === "Analyze Traffic" && (
          <>
            {heading(
              "Network Traffic Analysis",
              "Upload a compatible network traffic CSV file for classification."
            )}

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Upload Network Traffic</h2>
                  <p>
                    Use a cleaned CIC-IDS2017 CSV containing 78 numerical
                    features.
                  </p>
                </div>

                <span className="small-tag">XGBoost Model</span>
              </div>

              <div className="upload-box">
                <div className="upload-icon">⇧</div>
                <h3>Choose your CSV file</h3>
                <p>
                  Select a network traffic dataset from your computer.
                </p>

                <label className="upload-button">
                  Browse CSV File
                  <input
                    type="file"
                    accept=".csv"
                    onChange={handleFileChange}
                    hidden
                  />
                </label>

                {selectedFile && (
                  <div className="file-info">
                    <span>▤</span>

                    <div>
                      <strong>{selectedFile.name}</strong>
                      <small>
                        {records.length
                          ? `${records.length.toLocaleString()} valid records loaded · ${skippedRows.toLocaleString()} skipped`
                          : "Reading file or awaiting validation..."}
                      </small>
                    </div>

                    <span className="file-check">
                      {records.length > 0 ? "✓" : "…"}
                    </span>
                  </div>
                )}

                <button
                  className="primary-button analyze-button"
                  onClick={analyzeTraffic}
                  disabled={
                    !records.length ||
                    loading ||
                    apiStatus !== "Online"
                  }
                >
                  {loading
                    ? "Analyzing traffic..."
                    : "Run Threat Detection →"}
                </button>

                <p className="note">
                  All valid CSV rows containing 78 numeric features are
                  submitted for batch analysis. Invalid rows are skipped.
                </p>
              </div>
            </section>

            {error && (
              <div className="error-message">⚠ {error}</div>
            )}

            {result && (
              <section className="panel">
                <div className="panel-heading">
                  <div>
                    <h2>Batch Analysis Results</h2>
                    <p>
                      The model has completed classification of the valid
                      CSV records.
                    </p>
                  </div>

                  <span className="small-tag">
                    Analysis Complete
                  </span>
                </div>

                <section className="stats history-stats">
                  <div className="stat-card">
                    <span>Total Records Analysed</span>
                    <h2>
                      {result.total_records.toLocaleString()}
                    </h2>
                  </div>

                  <div className="stat-card">
                    <span>BENIGN Predictions</span>
                    <h2 className="green-text">
                      {result.benign_count.toLocaleString()}
                    </h2>
                  </div>

                  <div className="stat-card">
                    <span>ATTACK Predictions</span>
                    <h2 className="red-text">
                      {result.attack_count.toLocaleString()}
                    </h2>
                  </div>
                </section>

                {skippedRows > 0 && (
                  <p className="chart-footnote">
                    {skippedRows.toLocaleString()} invalid or incomplete
                    row(s) were skipped.
                  </p>
                )}

                <p className="saved-note">
                  ✓ Batch summary saved to your local prediction history.
                </p>

                <button
                  className="secondary-button"
                  onClick={() =>
                    setActivePage("Prediction History")
                  }
                >
                  View Prediction History →
                </button>
              </section>
            )}
          </>
        )}

        {/* PREDICTION HISTORY */}
        {activePage === "Prediction History" && (
          <>
            {heading(
              "Prediction History",
              "Review previously tested network traffic records."
            )}

            <section className="stats history-stats">
              <div className="stat-card">
                <span>Total Saved Tests</span>
                <h2>{history.length}</h2>
              </div>

              <div className="stat-card">
                <span>BENIGN Results</span>
                <h2 className="green-text">{benignCount}</h2>
              </div>

              <div className="stat-card">
                <span>ATTACK Results</span>
                <h2 className="red-text">{attackCount}</h2>
              </div>
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Saved Analysis Records</h2>
                  <p>
                    Results are saved in this browser on this computer.
                  </p>
                </div>

                <button
                  className="secondary-button"
                  onClick={() => downloadCSV(history)}
                  disabled={!history.length}
                >
                  ↓ Export CSV
                </button>
              </div>

              {history.length === 0 ? (
                <div className="empty-state">
                  <div>◷</div>
                  <h3>Your history is empty</h3>
                  <p>
                    Completed predictions will automatically appear here.
                  </p>

                  <button
                    className="primary-button"
                    onClick={() => setActivePage("Analyze Traffic")}
                  >
                    Analyze Traffic
                  </button>
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Date</th>
                        <th>Filename</th>
                        <th>Prediction</th>
                        <th>Confidence</th>
                        <th>Risk</th>
                        <th>Download</th>
                      </tr>
                    </thead>

                    <tbody>
                      {history.map((item) => (
                        <tr key={item.id}>
                          <td>{item.date}</td>
                          <td className="filename-cell">
                            {item.filename}
                          </td>

                          <td>
                            {item.prediction === "BATCH" ? (
                              `Batch: ${item.benign_count} BENIGN / ${item.attack_count} ATTACK`
                            ) : (
                              <span
                                className={`status-pill ${
                                  Number(item.target) === 1
                                    ? "danger"
                                    : "safe"
                                }`}
                              >
                                {item.prediction}
                              </span>
                            )}
                          </td>

                          <td>
                            {item.prediction === "BATCH"
                              ? `${item.total_records} records`
                              : `${item.confidence}%`}
                          </td>

                          <td>{item.risk_level}</td>

                          <td>
                            <button
                              className="icon-button"
                              title="Download this result"
                              onClick={() =>
                                downloadFile(
                                  JSON.stringify(item, null, 2),
                                  `CyberGuard-${item.prediction}-${item.id}.json`,
                                  "application/json"
                                )
                              }
                            >
                              ↓ JSON
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {history.length > 0 && (
                <div className="history-footer">
                  <span>
                    {history.length} saved prediction(s)
                  </span>

                  <button
                    className="danger-text-button"
                    onClick={clearHistory}
                  >
                    Clear History
                  </button>
                </div>
              )}
            </section>
          </>
        )}

        {/* REPORTS AND DOWNLOADS */}
        {activePage === "Reports & Downloads" && (
          <>
            {heading(
              "Reports & Downloads",
              "Export your saved network traffic prediction results."
            )}

            <section className="report-grid">
              <div className="report-card">
                <div className="report-icon">▤</div>
                <h3>CSV Report</h3>
                <p>
                  Download all saved predictions in spreadsheet-compatible
                  CSV format.
                </p>
                <div className="report-meta">
                  {history.length} saved records
                </div>

                <button
                  className="primary-button"
                  disabled={!history.length}
                  onClick={() => downloadCSV(history)}
                >
                  ↓ Download CSV
                </button>
              </div>

              <div className="report-card">
                <div className="report-icon">{"{}"}</div>
                <h3>JSON Report</h3>
                <p>
                  Download all prediction records with their complete
                  result information in JSON format.
                </p>
                <div className="report-meta">
                  {history.length} saved records
                </div>

                <button
                  className="primary-button"
                  disabled={!history.length}
                  onClick={() => downloadJSON(history)}
                >
                  ↓ Download JSON
                </button>
              </div>
            </section>

            <section className="panel">
              <h2>Report Information</h2>

              <p className="report-description">
                Reports include the analysis date, uploaded filename,
                predicted class, target value, confidence, risk level and
                prediction message. Only saved results are included.
              </p>

              {!history.length && (
                <div className="empty-state compact">
                  No saved results available. Analyze a CSV file first.
                </div>
              )}
            </section>
          </>
        )}

        {/* MODEL PERFORMANCE */}
        {activePage === "Model Performance" && (
          <>
            {heading(
              "Model Performance",
              "Comparison and evaluation of machine learning algorithms."
            )}

            <section className="stats">
              <div className="stat-card">
                <span>Selected Algorithm</span>
                <h2>XGBoost</h2>
                <p>Main prediction model</p>
              </div>

              <div className="stat-card">
                <span>Input Features</span>
                <h2>78</h2>
                <p>Network traffic attributes</p>
              </div>

              <div className="stat-card">
                <span>Classification</span>
                <h2>Binary</h2>
                <p>BENIGN / ATTACK</p>
              </div>

              <div className="stat-card">
                <span>Dataset</span>
                <h2>CIC-IDS2017</h2>
                <p>Network traffic dataset</p>
              </div>
            </section>

            <section className="panel">
              <h2>Algorithm Comparison</h2>

              <p className="report-description">
                Results from the project's stratified random train-test
                evaluation.
              </p>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Algorithm</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1 Score</th>
                      <th>ROC-AUC</th>
                    </tr>
                  </thead>

                  <tbody>
                    <tr>
                      <td>Logistic Regression</td>
                      <td>91.30%</td>
                      <td>70.54%</td>
                      <td>95.91%</td>
                      <td>81.29%</td>
                      <td>97.81%</td>
                    </tr>

                    <tr>
                      <td>Decision Tree</td>
                      <td>99.76%</td>
                      <td>99.08%</td>
                      <td>99.72%</td>
                      <td>99.40%</td>
                      <td>99.77%</td>
                    </tr>

                    <tr>
                      <td>Random Forest</td>
                      <td>99.87%</td>
                      <td>99.56%</td>
                      <td>99.79%</td>
                      <td>99.67%</td>
                      <td>99.99%</td>
                    </tr>

                    <tr className="highlight-row">
                      <td>
                        <strong>XGBoost (Selected)</strong>
                      </td>
                      <td>99.91%</td>
                      <td>99.66%</td>
                      <td>99.90%</td>
                      <td>99.78%</td>
                      <td>99.9955%</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <p className="chart-footnote">
                These are random stratified split results. They should not
                be interpreted as performance on unseen attack families.
              </p>
            </section>

            <section className="panel">
              <h2>Unseen-Day Evaluation</h2>

              <p className="report-description">
                An additional experiment trained the model using Monday
                to Thursday records and evaluated it on Friday records,
                containing attack families not present in training.
              </p>

              <div className="evaluation-grid">
                <div>
                  <span>Accuracy</span>
                  <strong>62.61%</strong>
                </div>
                <div>
                  <span>Precision</span>
                  <strong>99.74%</strong>
                </div>
                <div>
                  <span>Recall</span>
                  <strong>9.01%</strong>
                </div>
                <div>
                  <span>F1 Score</span>
                  <strong>0.1653</strong>
                </div>
              </div>

              <div className="evaluation-warning">
                <strong>Important finding</strong>
                <p>
                  The model showed a significant reduction in attack
                  detection on Friday's unseen attack families. This
                  indicates a generalization challenge caused by
                  differences in traffic patterns and attack distributions.
                </p>
              </div>
            </section>

            <section className="panel">
              <h2>Performance Interpretation</h2>

              <p className="report-description">
                XGBoost achieved the highest accuracy in the stratified
                random evaluation. However, the unseen-day experiment
                demonstrated that random-split performance does not
                guarantee detection of previously unseen attack patterns.
                Both results are reported to provide an honest assessment
                of the system.
              </p>
            </section>
          </>
        )}

        {/* SYSTEM ARCHITECTURE */}
        {activePage === "System Architecture" && (
          <>
            {heading(
              "System Architecture",
              "Workflow and components of the CyberGuard-AI intrusion detection system."
            )}

            <section className="panel architecture-panel">
              <h2>System Workflow</h2>

              <p className="report-description">
                The following architecture illustrates how network traffic
                records are processed and classified.
              </p>

              <div className="architecture-flow">
                {[
                  [
                    "01",
                    "CIC-IDS2017 Dataset",
                    "Network traffic records"
                  ],
                  [
                    "02",
                    "Data Preprocessing",
                    "Cleaning and handling missing values"
                  ],
                  [
                    "03",
                    "Feature Processing",
                    "78 numerical network features"
                  ],
                  [
                    "04",
                    "XGBoost Classifier",
                    "Machine learning prediction"
                  ],
                  [
                    "05",
                    "FastAPI Backend",
                    "Prediction API and response"
                  ],
                  [
                    "06",
                    "React Dashboard",
                    "Display BENIGN or ATTACK result"
                  ]
                ].map(([number, title, description], index, array) => (
                  <div key={number}>
                    <div className="architecture-node">
                      <span>{number}</span>
                      <h3>{title}</h3>
                      <p>{description}</p>
                    </div>

                    {index < array.length - 1 && (
                      <div className="architecture-arrow">↓</div>
                    )}
                  </div>
                ))}
              </div>
            </section>

            <section className="panel">
              <h2>Technology Components</h2>

              <div className="tech-grid">
                <div>
                  <strong>Python</strong>
                  <span>Machine learning development</span>
                </div>
                <div>
                  <strong>Pandas & NumPy</strong>
                  <span>Data processing</span>
                </div>
                <div>
                  <strong>XGBoost</strong>
                  <span>Classification algorithm</span>
                </div>
                <div>
                  <strong>FastAPI</strong>
                  <span>Backend REST API</span>
                </div>
                <div>
                  <strong>React</strong>
                  <span>Frontend dashboard</span>
                </div>
                <div>
                  <strong>Joblib</strong>
                  <span>Model serialization and loading</span>
                </div>
              </div>
            </section>
          </>
        )}

        {/* ABOUT PROJECT */}
        {activePage === "About Project" && (
          <>
            {heading(
              "About CyberGuard-AI",
              "Project overview, technologies and machine learning information."
            )}

            <section className="about-hero">
              <div className="about-logo">C</div>

              <div>
                <span className="eyebrow">
                  M.TECH COMPUTER SCIENCE PROJECT · 2026
                </span>

                <h2>CyberGuard-AI</h2>

                <p>
                  Intelligent Network Intrusion Detection System Using
                  Artificial Intelligence and Machine Learning.
                </p>
              </div>
            </section>

            <section className="panel">
              <h2>Project Objective</h2>

              <p className="report-description">
                CyberGuard-AI is a network traffic classification
                prototype developed to identify normal and potentially
                malicious network traffic using machine learning
                techniques. It uses network-flow features to classify
                records as BENIGN or ATTACK.
              </p>
            </section>

            <section className="panel">
              <h2>Technology Stack</h2>

              <div className="tech-grid">
                <div>
                  <strong>Python</strong>
                  <span>Backend language</span>
                </div>
                <div>
                  <strong>FastAPI</strong>
                  <span>REST API framework</span>
                </div>
                <div>
                  <strong>XGBoost</strong>
                  <span>Main ML classifier</span>
                </div>
                <div>
                  <strong>React</strong>
                  <span>Frontend interface</span>
                </div>
                <div>
                  <strong>Scikit-learn</strong>
                  <span>ML utilities and comparison</span>
                </div>
                <div>
                  <strong>CIC-IDS2017</strong>
                  <span>Network traffic dataset</span>
                </div>
              </div>
            </section>

            <section className="panel">
              <h2>Machine Learning Algorithms</h2>

              <div className="algorithm-list">
                <div>
                  Logistic Regression
                  <span>Model comparison</span>
                </div>
                <div>
                  Decision Tree
                  <span>Model comparison</span>
                </div>
                <div>
                  Random Forest
                  <span>Model comparison</span>
                </div>
                <div>
                  XGBoost
                  <span className="selected-model">
                    Main prediction model
                  </span>
                </div>
              </div>

              <p className="report-description">
                The model uses 78 numerical network traffic features.
                Its output is a binary classification: BENIGN (0) or
                ATTACK (1).
              </p>
            </section>

            <section className="panel limitation-panel">
              <h2>Current System Scope</h2>

              <p>
                This version analyzes all valid rows in uploaded CSV
                network-flow files using batch prediction. It does not
                yet capture live packets or automatically block network
                attacks.
              </p>
            </section>
          </>
        )}

        {error && activePage !== "Analyze Traffic" && (
          <div className="error-message">⚠ {error}</div>
        )}

        <footer className="app-footer">
          <div className="footer-links">
            <a href="#terms">Terms & Conditions</a>
            <a href="#privacy">Privacy Policy</a>
          </div>

          <p>
            © 2026 Supreet Vajjaramatti. All Rights Reserved.
          </p>
        </footer>
      </main>
    </div>
  );
}

export default App;