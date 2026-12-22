
import { useEffect, useState } from "react";
import Papa from "papaparse";
import "./App.css";

const API_URL =
  import.meta.env.VITE_API_URL ||
  `${window.location.protocol}//${window.location.hostname}:8000`;

const HISTORY_KEY = "cyberguard_prediction_history";
const THEME_KEY = "cyberguard_theme";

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
      item.benign_count ??
      (Number(item.target) === 0 ? 1 : 0),
    ATTACKCount:
      item.attack_count ??
      (Number(item.target) === 1 ? 1 : 0),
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

function App() {
  const [apiStatus, setApiStatus] = useState("Checking...");
  const [selectedFile, setSelectedFile] = useState(null);
  const [records, setRecords] = useState([]);
  const [skippedRows, setSkippedRows] = useState(0);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [attackRecords, setAttackRecords] = useState([]);
  const [attackDetailsTruncated, setAttackDetailsTruncated] = useState(false);
  const [activePage, setActivePage] = useState("Dashboard");
  const [history, setHistory] = useState(readHistory);

  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem(THEME_KEY) || "dark";
    } catch {
      return "dark";
    }
  });

  // Save the selected appearance.
  useEffect(() => {
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // Theme remains available for the current session.
    }
  }, [theme]);

  // Check backend health every 10 seconds.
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

  // Save prediction history in browser Local Storage.
  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    } catch {
      setError(
        "Browser storage is full. Export your history and clear old records."
      );
    }
  }, [history]);

  // Read and validate the uploaded CSV file.
  const handleFileChange = (event) => {
    const file = event.target.files?.[0];

    if (!file) return;

    setSelectedFile(file);
    setRecords([]);
    setSkippedRows(0);
    setResult(null);
    setAttackRecords([]);
    setAttackDetailsTruncated(false);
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
            // Label and Target are dataset labels, not model features.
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

  // Send all valid CSV records to the FastAPI batch endpoint.
 
  // Send records to FastAPI in smaller batches.
  
  const analyzeTraffic = async () => {
    if (!records.length) {
      setError("Please upload a valid CSV file first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);
    setAttackRecords([]);
    setAttackDetailsTruncated(false);

    try {
      const batchSize = 20000;

      let totalRecords = 0;
      let benignCount = 0;
      let attackCount = 0;
      const allAttackRecords = [];
      let detailsTruncated = false;

      const totalBatches = Math.ceil(records.length / batchSize);

      console.log("========== BATCH ANALYSIS STARTED ==========");
      console.log("Total valid CSV records:", records.length);
      console.log("Batch size:", batchSize);
      console.log("Total batches:", totalBatches);

      for (let i = 0; i < records.length; i += batchSize) {
        const batch = records.slice(i, i + batchSize);
        const batchNumber = Math.floor(i / batchSize) + 1;

        console.log(
          `Processing batch ${batchNumber}/${totalBatches} | Records: ${batch.length}`
        );

        const response = await fetch(`${API_URL}/predict/batch`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({ records: batch })
        });

        let data;

        try {
          data = await response.json();
        } catch {
          throw new Error(
            `Batch ${batchNumber}: Backend returned an invalid response.`
          );
        }

        if (!response.ok) {
          const detail =
            typeof data.detail === "string"
              ? data.detail
              : JSON.stringify(
                  data.detail || "Batch prediction failed."
                );

          throw new Error(`Batch ${batchNumber} failed: ${detail}`);
        }

        const batchTotal = Number(data.total_records);
        const batchBenign = Number(data.benign_count);
        const batchAttack = Number(data.attack_count);

        if (
          !Number.isSafeInteger(batchTotal) ||
          !Number.isSafeInteger(batchBenign) ||
          !Number.isSafeInteger(batchAttack) ||
          batchTotal !== batch.length ||
          batchBenign < 0 ||
          batchAttack < 0 ||
          batchBenign + batchAttack !== batchTotal
        ) {
          throw new Error(
            `Batch ${batchNumber}: Invalid prediction counts received from backend.`
          );
        }

        totalRecords += batchTotal;
        benignCount += batchBenign;
        attackCount += batchAttack;

        const batchAttackRecords = Array.isArray(data.attack_records)
          ? data.attack_records
          : [];

        batchAttackRecords.forEach((item) => {
          const localRecordNumber = Number(item.record_number);

          if (
            Number.isSafeInteger(localRecordNumber) &&
            localRecordNumber >= 1 &&
            localRecordNumber <= batch.length
          ) {
            allAttackRecords.push({
              ...item,
              record_number: i + localRecordNumber
            });
          }
        });

        if (data.attack_details_truncated === true) {
          detailsTruncated = true;
        }

        console.log("Batch result:", {
          batchNumber,
          batchSize: batch.length,
          total: batchTotal,
          benign: batchBenign,
          attack: batchAttack,
          attackDetailsReturned: batchAttackRecords.length,
          detailsTruncated: data.attack_details_truncated === true
        });

        console.log("Running totals:", {
          totalRecords,
          benignCount,
          attackCount,
          attackDetailsCollected: allAttackRecords.length
        });
      }

      if (
        totalRecords !== records.length ||
        benignCount + attackCount !== totalRecords
      ) {
        throw new Error(
          "Final count mismatch. Please check the backend batch responses."
        );
      }

      const finalResult = {
        total_records: totalRecords,
        benign_count: benignCount,
        attack_count: attackCount
      };

      console.log("========== FINAL ANALYSIS RESULT ==========");
      console.log(finalResult);
      console.log(
        "Individual ATTACK records collected:",
        allAttackRecords.length
      );

      setResult(finalResult);
      setAttackRecords(allAttackRecords);
      setAttackDetailsTruncated(detailsTruncated);

      const savedRecord = {
        id: `${Date.now()}-${Math.random()
          .toString(36)
          .slice(2, 8)}`,
        date: new Date().toLocaleString(),
        filename: selectedFile?.name || "Unknown file",
        prediction: "BATCH",
        target: null,
        confidence: null,
        risk_level: "SUMMARY",
        message: `Batch analysis completed for ${totalRecords} records.`,
        total_records: totalRecords,
        benign_count: benignCount,
        attack_count: attackCount,
        skipped_rows: skippedRows
      };

      setHistory((previous) => [savedRecord, ...previous]);
      console.log("Batch analysis completed successfully.");
    } catch (err) {
      console.error("Batch analysis error:", err);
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

  // Summary statistics from saved predictions.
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
      ? (latestBatch.benign_count /
          latestBatch.total_records) *
        100
      : 0;

  const latestAttackPercentage =
    latestBatch?.total_records > 0
      ? (latestBatch.attack_count /
          latestBatch.total_records) *
        100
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
              "Welcome to your AI-based network intrusion detection system."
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
                  onClick={() =>
                    setActivePage("Analyze Traffic")
                  }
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
                <p>Deployed classification model</p>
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
                <h2>{benignCount.toLocaleString()}</h2>
                <p>Saved BENIGN results</p>
              </div>

              <div className="stat-card">
                <div className="stat-icon red">!</div>
                <span>Attack Predictions</span>
                <h2>{attackCount.toLocaleString()}</h2>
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
                      style={{
                        width: `${benignPercentage}%`
                      }}
                    />
                  </div>
                  <strong>
                    {benignCount.toLocaleString()}
                  </strong>
                </div>

                <div className="chart-row">
                  <span>ATTACK</span>
                  <div className="chart-track">
                    <div
                      className="chart-bar attack-bar"
                      style={{
                        width: `${attackPercentage}%`
                      }}
                    />
                  </div>
                  <strong>
                    {attackCount.toLocaleString()}
                  </strong>
                </div>

                <p className="chart-footnote">
                  Based on {totalPredictions.toLocaleString()} saved
                  prediction records.
                </p>
              </div>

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
                              ? `${Number(
                                  item.total_records
                                ).toLocaleString()} records`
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
                      The deployed XGBoost model has classified the valid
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
                      {Number(
                        result.total_records || 0
                      ).toLocaleString()}
                    </h2>
                  </div>

                  <div className="stat-card">
                    <span>BENIGN Predictions</span>
                    <h2 className="green-text">
                      {Number(
                        result.benign_count || 0
                      ).toLocaleString()}
                    </h2>
                  </div>

                  <div className="stat-card">
                    <span>ATTACK Predictions</span>
                    <h2 className="red-text">
                      {Number(
                        result.attack_count || 0
                      ).toLocaleString()}
                    </h2>
                  </div>
                </section>

                {skippedRows > 0 && (
                  <p className="chart-footnote">
                    {skippedRows.toLocaleString()} invalid or incomplete
                    row(s) were skipped.
                  </p>
                )}

                {/* INDIVIDUAL ATTACK DETAILS */}
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Individual Attack Details</h2>
                      <p>
                        Suspicious records identified by the deployed XGBoost model.
                      </p>
                    </div>
                    <span className="small-tag">
                      {attackRecords.length.toLocaleString()} Records
                    </span>
                  </div>

                  {attackDetailsTruncated && (
                    <div className="evaluation-warning">
                      <strong>Attack details partially displayed</strong>
                      <p>
                        The backend limits individual attack details to 500 records
                        per batch. Aggregate ATTACK counts remain complete, but
                        some individual records may not be displayed.
                      </p>
                    </div>
                  )}

                  {attackRecords.length === 0 ? (
                    <div className="empty-state compact">
                      <h3>No individual ATTACK records returned</h3>
                      <p>
                        No ATTACK records were returned by the model for this analysis.
                      </p>
                    </div>
                  ) : (
                    <>
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>Valid Record #</th>
                              <th>Prediction</th>
                              <th>Confidence</th>
                              <th>Risk Level</th>
                              <th>Features</th>
                            </tr>
                          </thead>
                          <tbody>
                            {attackRecords.map((item) => (
                              <tr key={item.record_number}>
                                <td>
                                  {Number(item.record_number).toLocaleString()}
                                </td>
                                <td>
                                  <span className="status-pill danger">
                                    {item.prediction}
                                  </span>
                                </td>
                                <td>{item.confidence}%</td>
                                <td>
                                  <span
                                    className={`status-pill ${
                                      item.risk_level === "HIGH"
                                        ? "danger"
                                        : item.risk_level === "MEDIUM"
                                          ? "warning"
                                          : "safe"
                                    }`}
                                  >
                                    {item.risk_level}
                                  </span>
                                </td>
                                <td>
                                  <details>
                                    <summary>View features</summary>
                                    <pre className="attack-feature-json">
                                      {JSON.stringify(item.features, null, 2)}
                                    </pre>
                                  </details>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <p className="chart-footnote">
                        Displaying {attackRecords.length.toLocaleString()} individual
                        ATTACK records returned by the backend. Record numbers refer
                        to valid CSV row order.
                      </p>
                    </>
                  )}
                </section>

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
                <h2 className="green-text">
                  {benignCount.toLocaleString()}
                </h2>
              </div>

              <div className="stat-card">
                <span>ATTACK Results</span>
                <h2 className="red-text">
                  {attackCount.toLocaleString()}
                </h2>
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
                    onClick={() =>
                      setActivePage("Analyze Traffic")
                    }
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
                              ? `${Number(
                                  item.total_records
                                ).toLocaleString()} records`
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
                prediction message. Batch reports contain aggregate
                classification counts. Only saved results are included.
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
              "Offline model comparison and evaluation results from the project experiments."
            )}

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>How to Read This Page</h2>
                  <p>
                    These are saved experiment results, not a live
                    evaluation of the currently uploaded CSV.
                  </p>
                </div>
                <span className="small-tag">
                  Offline Evaluation
                </span>
              </div>

              <div className="evaluation-grid">
                <div>
                  <span>Deployed Model</span>
                  <strong>XGBoost</strong>
                </div>
                <div>
                  <span>Input Features</span>
                  <strong>78</strong>
                </div>
                <div>
                  <span>Output Classes</span>
                  <strong>2</strong>
                </div>
                <div>
                  <span>Dataset</span>
                  <strong>CIC-IDS2017</strong>
                </div>
              </div>

              <p className="report-description">
                The Analyze Traffic page uses the deployed XGBoost
                pipeline through FastAPI. The experiments below were
                conducted separately and their results are displayed here
                for reporting and comparison.
              </p>
            </section>

            <section className="panel">
              <h2>Experiment 1 – Stratified Random Evaluation</h2>

              <p className="report-description">
                The original model comparison used a stratified random
                train-test evaluation. The following are the recorded
                results from that evaluation.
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
                        <strong>XGBoost</strong>
                        <span className="selected-model">
                          Selected model
                        </span>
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
                This is a separate earlier evaluation. Its results should
                not be mixed with the Experiment A or Experiment B results.
              </p>
            </section>

            <section className="panel">
              <h2>Experiment A – Friday Unseen-Day Evaluation</h2>

              <p className="report-description">
                In this experiment, the model was trained using Monday
                to Thursday network traffic records and evaluated using
                Friday records that were held out from training and
                tuning.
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
                  <strong>16.53%</strong>
                </div>
              </div>

              <div className="evaluation-warning">
                <strong>Important finding</strong>
                <p>
                  The model detected only a small proportion of the
                  attacks in the Friday holdout. This shows that strong
                  random-split results do not necessarily mean that a
                  model will generalize to traffic collected on a
                  different day or containing different attack patterns.
                </p>
              </div>
            </section>

            <section className="panel">
              <h2>Experiment B – Family-Aware Grouped Benchmark</h2>

              <p className="report-description">
                Experiment B compared five machine learning and deep
                learning algorithms. It used grouped train, validation
                and test splits to prevent identical feature-vector
                groups from appearing in more than one split.
              </p>

              <div className="evaluation-grid">
                <div>
                  <span>Training Records</span>
                  <strong>159,707</strong>
                </div>
                <div>
                  <span>Validation Records</span>
                  <strong>39,927</strong>
                </div>
                <div>
                  <span>Test Records</span>
                  <strong>49,909</strong>
                </div>
                <div>
                  <span>Input Features</span>
                  <strong>78</strong>
                </div>
              </div>

              <h3>Algorithms Compared</h3>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Algorithm</th>
                      <th>Model Type</th>
                      <th>Validation F1 Score</th>
                    </tr>
                  </thead>

                  <tbody>
                    <tr>
                      <td>Logistic Regression – Baseline</td>
                      <td>Machine Learning</td>
                      <td>92.147%</td>
                    </tr>
                    <tr>
                      <td>Logistic Regression – Weighted</td>
                      <td>Machine Learning</td>
                      <td>88.360%</td>
                    </tr>
                    <tr>
                      <td>Decision Tree – Weighted</td>
                      <td>Machine Learning</td>
                      <td>99.788%</td>
                    </tr>
                    <tr>
                      <td>Random Forest – Baseline</td>
                      <td>Machine Learning</td>
                      <td>99.862%</td>
                    </tr>
                    <tr>
                      <td>ANN / MLP – Baseline</td>
                      <td>Deep Learning</td>
                      <td>98.171%</td>
                    </tr>
                    <tr>
                      <td>ANN / MLP – Weighted</td>
                      <td>Deep Learning</td>
                      <td>96.530%</td>
                    </tr>
                    <tr>
                      <td>XGBoost – Weighted</td>
                      <td>Machine Learning</td>
                      <td>99.906%</td>
                    </tr>
                    <tr className="highlight-row">
                      <td>
                        <strong>XGBoost – Baseline</strong>
                        <span className="selected-model">
                          Selected model
                        </span>
                      </td>
                      <td>Machine Learning</td>
                      <td>
                        <strong>99.923%</strong>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <p className="chart-footnote">
                The table displays the recorded validation F1 scores
                available for these configurations. It does not imply
                that unlisted baseline or weighted configurations were
                not trained. XGBoost Baseline was selected using
                validation F1.
              </p>

              <h3>Selected XGBoost – Validation Metrics</h3>

              <div className="evaluation-grid">
                <div>
                  <span>Accuracy</span>
                  <strong>99.920%</strong>
                </div>
                <div>
                  <span>Precision</span>
                  <strong>99.875%</strong>
                </div>
                <div>
                  <span>Recall</span>
                  <strong>99.971%</strong>
                </div>
                <div>
                  <span>F1 Score</span>
                  <strong>99.923%</strong>
                </div>
              </div>

              <p className="chart-footnote">
                Validation ROC-AUC: 99.996%.
              </p>
            </section>

            <section className="panel">
              <h2>Experiment B – Final Reserved Test Results</h2>

              <p className="report-description">
                After selecting XGBoost Baseline using the validation
                results, the saved model was evaluated on the reserved
                test split. The test split was not used for model
                training or model selection.
              </p>

              <div className="evaluation-grid">
                <div>
                  <span>Accuracy</span>
                  <strong>99.9279%</strong>
                </div>
                <div>
                  <span>Precision</span>
                  <strong>99.9074%</strong>
                </div>
                <div>
                  <span>Recall</span>
                  <strong>99.9537%</strong>
                </div>
                <div>
                  <span>F1 Score</span>
                  <strong>99.9306%</strong>
                </div>
              </div>

              <div className="evaluation-grid">
                <div>
                  <span>ROC-AUC</span>
                  <strong>99.9974%</strong>
                </div>
                <div>
                  <span>Specificity</span>
                  <strong>99.9000%</strong>
                </div>
                <div>
                  <span>False Positive Rate</span>
                  <strong>0.1000%</strong>
                </div>
                <div>
                  <span>Test Records</span>
                  <strong>49,909</strong>
                </div>
              </div>

              <h3>Confusion Matrix</h3>

              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Actual / Predicted</th>
                      <th>BENIGN</th>
                      <th>ATTACK</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>BENIGN</td>
                      <td>23,973 (TN)</td>
                      <td>24 (FP)</td>
                    </tr>
                    <tr>
                      <td>ATTACK</td>
                      <td>12 (FN)</td>
                      <td>25,900 (TP)</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <p className="chart-footnote">
                The test set contained 23,997 BENIGN records and 25,912
                ATTACK records. The confusion matrix contains 36
                classification errors.
              </p>

              <div className="evaluation-warning">
                <strong>Evaluation limitation</strong>
                <p>
                  Experiment B separated identical feature-vector groups
                  across train, validation and test. However, records
                  from the same original CIC-IDS2017 capture files can
                  still occur in different splits. Therefore, this
                  experiment is not an unseen-capture-file evaluation
                  and does not guarantee the same performance on
                  real-world network traffic.
                </p>
              </div>
            </section>

            <section className="panel">
              <h2>Deep Learning Model – ANN / MLP</h2>

              <p className="report-description">
                Experiment B also included an Artificial Neural Network
                using a Multi-Layer Perceptron (MLP). This is the
                project's deep learning comparison model.
              </p>

              <div className="tech-grid">
                <div>
                  <strong>Architecture</strong>
                  <span>Two hidden layers: 128 and 64 neurons</span>
                </div>
                <div>
                  <strong>Activation</strong>
                  <span>ReLU</span>
                </div>
                <div>
                  <strong>Optimizer</strong>
                  <span>Adam</span>
                </div>
                <div>
                  <strong>Baseline Validation F1</strong>
                  <span>98.171%</span>
                </div>
              </div>

              <p className="report-description">
                ANN/MLP was trained and evaluated as a comparison
                algorithm. XGBoost Baseline achieved the highest
                validation F1 among the recorded configurations and
                was selected as the final model.
              </p>

              <div className="evaluation-warning">
                <strong>Which model does the application use?</strong>
                <p>
                  The current FastAPI prediction service loads the
                  XGBoost pipeline. It does not load or serve the
                  ANN/MLP model. The ANN/MLP results are displayed here
                  as offline experiment results.
                </p>
              </div>
            </section>

            <section className="panel">
              <h2>Overall Performance Interpretation</h2>

              <p className="report-description">
                The project reports multiple evaluations because each
                experiment examines a different aspect of model
                performance. The original stratified evaluation provides
                a baseline comparison. Experiment A examines performance
                on a separate Friday capture day. Experiment B compares
                machine learning and deep learning configurations using
                grouped feature-vector splits and evaluates the selected
                XGBoost model on a reserved test split.
              </p>

              <p className="report-description">
                The results should be interpreted with their evaluation
                limitations. In particular, Experiment A demonstrates
                difficulty generalizing to Friday traffic, while
                Experiment B does not represent a fully capture-file-
                separated or real-world network evaluation.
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
              <h2>Deployed Application Workflow</h2>

              <p className="report-description">
                This workflow shows how uploaded network traffic records
                are processed by the deployed XGBoost model.
              </p>

              <div className="architecture-flow">
                {[
                  [
                    "01",
                    "CIC-IDS2017 CSV",
                    "Uploaded network traffic records"
                  ],
                  [
                    "02",
                    "Data Preprocessing",
                    "Numeric conversion and invalid-row handling"
                  ],
                  [
                    "03",
                    "Feature Processing",
                    "78 numerical network traffic features"
                  ],
                  [
                    "04",
                    "XGBoost Pipeline",
                    "Median imputation followed by XGBoost classification"
                  ],
                  [
                    "05",
                    "FastAPI Backend",
                    "Batch prediction API and response"
                  ],
                  [
                    "06",
                    "React Dashboard",
                    "Display BENIGN and ATTACK prediction counts"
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
              <h2>Experiment Workflow</h2>

              <p className="report-description">
                The following algorithms were also evaluated during
                offline model comparison. They are not all deployed
                in the current prediction API.
              </p>

              <div className="tech-grid">
                <div>
                  <strong>Logistic Regression</strong>
                  <span>Machine learning comparison</span>
                </div>
                <div>
                  <strong>Decision Tree</strong>
                  <span>Machine learning comparison</span>
                </div>
                <div>
                  <strong>Random Forest</strong>
                  <span>Machine learning comparison</span>
                </div>
                <div>
                  <strong>ANN / MLP</strong>
                  <span>Deep learning comparison model</span>
                </div>
                <div>
                  <strong>XGBoost</strong>
                  <span>Selected and deployed model</span>
                </div>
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
                  <span>Dataset processing and numerical operations</span>
                </div>
                <div>
                  <strong>Scikit-learn</strong>
                  <span>Preprocessing, evaluation and MLP implementation</span>
                </div>
                <div>
                  <strong>XGBoost</strong>
                  <span>Deployed classification algorithm</span>
                </div>
                <div>
                  <strong>FastAPI</strong>
                  <span>Backend REST API</span>
                </div>
                <div>
                  <strong>React + Vite</strong>
                  <span>Frontend dashboard</span>
                </div>
                <div>
                  <strong>Joblib</strong>
                  <span>Model serialization and loading</span>
                </div>
                <div>
                  <strong>CIC-IDS2017</strong>
                  <span>Network traffic dataset</span>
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
                  AI-Based Network Intrusion Detection System.
                </p>
              </div>
            </section>

            <section className="panel">
              <h2>Project Objective</h2>

              <p className="report-description">
                CyberGuard-AI is an AI-based network intrusion detection
                prototype developed to identify normal and potentially
                malicious network traffic using machine learning
                techniques. It uses 78 numerical network-flow features
                to classify records as BENIGN or ATTACK.
              </p>
            </section>

            <section className="panel">
              <h2>Technology Stack</h2>

              <div className="tech-grid">
                <div>
                  <strong>Python</strong>
                  <span>Backend and machine learning language</span>
                </div>
                <div>
                  <strong>FastAPI</strong>
                  <span>REST API framework</span>
                </div>
                <div>
                  <strong>XGBoost</strong>
                  <span>Main deployed ML classifier</span>
                </div>
                <div>
                  <strong>React + Vite</strong>
                  <span>Frontend interface</span>
                </div>
                <div>
                  <strong>Scikit-learn</strong>
                  <span>Preprocessing and model comparison</span>
                </div>
                <div>
                  <strong>Pandas & NumPy</strong>
                  <span>Data processing</span>
                </div>
                <div>
                  <strong>Joblib</strong>
                  <span>Model saving and loading</span>
                </div>
                <div>
                  <strong>CIC-IDS2017</strong>
                  <span>Network traffic dataset</span>
                </div>
              </div>
            </section>

            <section className="panel">
              <h2>Machine Learning and Deep Learning Algorithms</h2>

              <div className="algorithm-list">
                <div>
                  Logistic Regression
                  <span>Machine learning comparison</span>
                </div>
                <div>
                  Decision Tree
                  <span>Machine learning comparison</span>
                </div>
                <div>
                  Random Forest
                  <span>Machine learning comparison</span>
                </div>
                <div>
                  ANN / MLP
                  <span>Deep learning comparison model – Experiment B</span>
                </div>
                <div>
                  XGBoost
                  <span className="selected-model">
                    Selected and deployed prediction model
                  </span>
                </div>
              </div>

              <p className="report-description">
                Experiment B compared traditional machine learning
                algorithms with an ANN/MLP deep learning model.
                XGBoost Baseline was selected based on its validation
                performance and is the model currently used by the
                FastAPI prediction service.
              </p>

              <p className="report-description">
                The system performs binary classification:
                BENIGN (0) or ATTACK (1). It does not identify the
                exact attack family in its current deployed prediction
                output.
              </p>
            </section>

            <section className="panel limitation-panel">
              <h2>Current System Scope and Limitations</h2>

              <p>
                This version analyzes valid rows in uploaded CSV
                network-flow files using batch prediction. It does not
                currently capture live network packets or automatically
                block attacks.
              </p>

              <p>
                The Model Performance page presents saved offline
                experiment results. It does not retrain models or
                automatically evaluate each newly uploaded CSV.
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
