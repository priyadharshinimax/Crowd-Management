import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from 'chart.js'
import { Line } from 'react-chartjs-2'

const API_BASE = import.meta.env.VITE_API_BASE || `${window.location.protocol}//${window.location.hostname}:8000`

const MODE_CONFIG = {
  fast: {
    imageMaxSide: 960,
    videoMaxSide: 720,
    sampleEvery: 45,
    label: 'Fast',
    hint: 'Best speed with lightweight sampling.',
  },
  balanced: {
    imageMaxSide: 1280,
    videoMaxSide: 960,
    sampleEvery: 30,
    label: 'Balanced',
    hint: 'Recommended mix of speed and accuracy.',
  },
  accurate: {
    imageMaxSide: 2160,
    videoMaxSide: 1920,
    sampleEvery: 1,
    label: 'Accurate',
    hint: 'Highest detail and denser sampling for better accuracy.',
  },
}

const ACCURACY_TUNING = {
  image: { conf: 0.7, iou: 0.5, augment: false, smoothing: 1, minBoxAreaRatio: 0.0008 },
  video: { conf: 0.24, iou: 0.5, augment: true, smoothing: 5 },
  webcam: { conf: 0.24, iou: 0.5, augment: true, smoothing: 4 },
}

const WEBCAM_UPLOAD_INTERVAL_MS = 2000

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend, Filler)

function getSeverity(density) {
  if (density === 'HIGH') return 'high'
  if (density === 'MEDIUM') return 'medium'
  return 'low'
}

function formatDate(ts) {
  if (!ts) return '--'
  const date = new Date(ts)
  if (Number.isNaN(date.getTime())) return '--'
  return date.toLocaleString()
}

function resolveCount(result) {
  const candidates = [result?.count, result?.corrected_count, result?.raw_count]
  for (const value of candidates) {
    if (typeof value === 'number' && Number.isFinite(value)) return value
    const parsed = Number(value)
    if (Number.isFinite(parsed)) return parsed
  }
  return '--'
}

function resolveDetectedPeople(result) {
  const detections = result?.confidence?.detections
  if (typeof detections === 'number' && Number.isFinite(detections)) return detections
  const boxes = result?.confidence?.boxes
  if (Array.isArray(boxes)) return boxes.length
  return resolveCount(result)
}

function resolveAlertMechanism(result) {
  const mechanism = String(result?.alert_mechanism || '').trim()
  if (mechanism) return mechanism
  if (result?.alert) return 'rule-based'
  return 'none'
}

function formatWebcamStartupError(err) {
  const name = String(err?.name || '')
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Camera permission denied. Allow webcam access in the browser and try again.'
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No camera device found. Connect a webcam and try again.'
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Camera is busy in another app. Close other camera apps and try again.'
  }
  if (name === 'OverconstrainedError' || name === 'ConstraintNotSatisfiedError') {
    return 'Requested camera mode is not available on this device. Retrying with fallback camera mode failed.'
  }
  return err?.message || 'Unable to start webcam'
}

function App() {
  const [health, setHealth] = useState(null)
  const [latest, setLatest] = useState(null)
  const [records, setRecords] = useState([])
  const [error, setError] = useState('')
  const analysisMode = 'accurate'
  const [selectedImage, setSelectedImage] = useState(null)
  const [analysisResult, setAnalysisResult] = useState(null)
  const [analyzeError, setAnalyzeError] = useState('')
  const [selectedVideo, setSelectedVideo] = useState(null)
  const [videoResult, setVideoResult] = useState(null)
  const [videoError, setVideoError] = useState('')
  const [webcamResult, setWebcamResult] = useState(null)
  const [webcamError, setWebcamError] = useState('')
  const [persist, setPersist] = useState(true)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [isVideoAnalyzing, setIsVideoAnalyzing] = useState(false)
  const [webcamPersist, setWebcamPersist] = useState(true)
  const [webcamActive, setWebcamActive] = useState(false)
  const [isWebcamStarting, setIsWebcamStarting] = useState(false)
  const inFlightRef = useRef(false)
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const webcamBusyRef = useRef(false)
  const webcamStreamRef = useRef(null)
  const webcamTimerRef = useRef(null)

  const previewUrl = useMemo(() => {
    if (!selectedImage) return ''
    return URL.createObjectURL(selectedImage)
  }, [selectedImage])

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl)
      }
    }
  }, [previewUrl])

  const healthConnected = !error && Boolean(health)
  const selectedMode = MODE_CONFIG[analysisMode] || MODE_CONFIG.balanced
  const webcamMode = analysisMode
  const webcamSelectedMode = MODE_CONFIG[webcamMode] || MODE_CONFIG.balanced

  const sortedRecords = useMemo(() => {
    return [...records]
      .filter((item) => item?.timestamp)
      .sort((a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime())
  }, [records])

  const effectiveLatest = useMemo(() => {
    if (latest?.timestamp) return latest
    return sortedRecords.length ? sortedRecords[sortedRecords.length - 1] : null
  }, [latest, sortedRecords])

  const latestSeverity = getSeverity(effectiveLatest?.density)
  const hasAlert = Boolean(effectiveLatest?.alert)
  const recentRows = useMemo(() => [...sortedRecords].reverse(), [sortedRecords])

  const trendSeries = useMemo(() => {
    const windowSize = 5
    return sortedRecords.map((entry, idx) => {
      const start = Math.max(0, idx - windowSize + 1)
      const windowSlice = sortedRecords.slice(start, idx + 1)
      const sum = windowSlice.reduce((acc, point) => acc + Number(point.count || 0), 0)
      return Number((sum / windowSlice.length).toFixed(2))
    })
  }, [sortedRecords])

  const chartLabels = useMemo(
    () => sortedRecords.map((item) => new Date(item.timestamp).toLocaleTimeString()),
    [sortedRecords],
  )

  const crowdChartData = useMemo(
    () => ({
      labels: chartLabels,
      datasets: [
        {
          label: 'Crowd Count',
          data: sortedRecords.map((item) => Number(item.count || 0)),
          borderColor: '#1858d8',
          backgroundColor: 'rgba(24, 88, 216, 0.15)',
          pointRadius: 2,
          tension: 0.3,
          fill: true,
        },
      ],
    }),
    [chartLabels, sortedRecords],
  )

  const trendChartData = useMemo(
    () => ({
      labels: chartLabels,
      datasets: [
        {
          label: 'Trend (5-point moving avg)',
          data: trendSeries,
          borderColor: '#0e9f6e',
          backgroundColor: 'rgba(14, 159, 110, 0.12)',
          pointRadius: 1,
          tension: 0.35,
          fill: true,
        },
      ],
    }),
    [chartLabels, trendSeries],
  )

  const chartOptions = useMemo(
    () => ({
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: 'top',
          labels: {
            boxWidth: 12,
          },
        },
      },
      scales: {
        y: {
          beginAtZero: true,
          ticks: {
            precision: 0,
          },
        },
      },
    }),
    [],
  )

  const getJson = useCallback(async (path, init = undefined) => {
    let response
    try {
      response = await fetch(`${API_BASE}${path}`, init)
    } catch {
      throw new Error(`Cannot reach backend at ${API_BASE}. Start API on port 8000 and check VITE_API_BASE.`)
    }
    if (!response.ok) {
      const text = await response.text()
      throw new Error(`HTTP ${response.status}: ${text || 'Request failed'}`)
    }
    return response.json()
  }, [])

  const refreshData = useCallback(async () => {
    if (inFlightRef.current) return
    inFlightRef.current = true

    try {
      const healthData = await getJson('/health')
      setHealth(healthData)

      setError('')

      try {
        const latestData = await getJson('/records/latest')
        setLatest(latestData)
      } catch {
        setLatest(null)
      }

      try {
        const recordData = await getJson('/records?limit=100')
        setRecords(recordData.items || [])
      } catch {
        setRecords([])
      }
    } catch (err) {
      setError(err.message || 'Could not fetch dashboard data')
      setHealth(null)
      setLatest(null)
      setRecords([])
    } finally {
      inFlightRef.current = false
    }
  }, [getJson])

  useEffect(() => {
    refreshData()
    const timer = window.setInterval(refreshData, 2000)
    return () => window.clearInterval(timer)
  }, [refreshData])

  const onAnalyzeImage = async (event) => {
    event.preventDefault()
    if (!selectedImage) {
      setAnalyzeError('Please choose an image first.')
      return
    }

    try {
      setIsAnalyzing(true)
      setAnalyzeError('')
      const formData = new FormData()
      formData.append('image', selectedImage)

      const params = new URLSearchParams({
        persist: persist ? 'true' : 'false',
        quality_profile: analysisMode,
        max_frame_side: String(selectedMode.imageMaxSide),
        model_imgsz: '1600',
        source_key: 'upload-dashboard',
        conf_override: String(ACCURACY_TUNING.image.conf),
        iou_override: String(ACCURACY_TUNING.image.iou),
        augment_override: String(ACCURACY_TUNING.image.augment),
        min_box_area_ratio: String(ACCURACY_TUNING.image.minBoxAreaRatio),
        smoothing_window: String(ACCURACY_TUNING.image.smoothing),
      })

      const result = await getJson(`/analyze-image?${params.toString()}`, {
        method: 'POST',
        body: formData,
      })

      setAnalysisResult(result)
      await refreshData()
    } catch (err) {
      setAnalyzeError(err.message || 'Image analysis failed')
      setAnalysisResult(null)
    } finally {
      setIsAnalyzing(false)
    }
  }

  const onAnalyzeVideo = async (event) => {
    event.preventDefault()
    if (!selectedVideo) {
      setVideoError('Please choose a video first.')
      return
    }

    try {
      setIsVideoAnalyzing(true)
      setVideoError('')
      const formData = new FormData()
      formData.append('video', selectedVideo)

      const params = new URLSearchParams({
        persist: persist ? 'true' : 'false',
        quality_profile: analysisMode,
        max_frame_side: String(selectedMode.videoMaxSide),
        sample_every_n_frames: String(selectedMode.sampleEvery),
        source_key: 'video-dashboard',
        conf_override: String(ACCURACY_TUNING.video.conf),
        iou_override: String(ACCURACY_TUNING.video.iou),
        augment_override: String(ACCURACY_TUNING.video.augment),
        smoothing_window: String(ACCURACY_TUNING.video.smoothing),
      })

      const result = await getJson(`/analyze-video?${params.toString()}`, {
        method: 'POST',
        body: formData,
      })

      setVideoResult(result)
      await refreshData()
    } catch (err) {
      setVideoError(err.message || 'Video analysis failed')
      setVideoResult(null)
    } finally {
      setIsVideoAnalyzing(false)
    }
  }

  const captureWebcamFrameAndAnalyze = useCallback(async () => {
    const videoElement = videoRef.current
    const canvasElement = canvasRef.current
    if (!videoElement || !canvasElement || webcamBusyRef.current) {
      return
    }

    if (videoElement.videoWidth <= 0 || videoElement.videoHeight <= 0) {
      return
    }

    webcamBusyRef.current = true
    try {
      const targetWidth = Math.min(videoElement.videoWidth, webcamSelectedMode.imageMaxSide)
      const scale = targetWidth / videoElement.videoWidth
      const targetHeight = Math.max(1, Math.round(videoElement.videoHeight * scale))

      canvasElement.width = targetWidth
      canvasElement.height = targetHeight
      const context = canvasElement.getContext('2d')
      context?.drawImage(videoElement, 0, 0, targetWidth, targetHeight)

      const blob = await new Promise((resolve) => {
        canvasElement.toBlob(resolve, 'image/jpeg', 0.92)
      })
      if (!blob) {
        throw new Error('Could not capture webcam frame')
      }

      const formData = new FormData()
      formData.append('image', blob, 'webcam.jpg')

      const params = new URLSearchParams({
        persist: webcamPersist ? 'true' : 'false',
        quality_profile: webcamMode,
        max_frame_side: String(webcamSelectedMode.imageMaxSide),
        source_key: 'webcam-live',
        save_interval_seconds: '2',
        conf_override: String(ACCURACY_TUNING.webcam.conf),
        iou_override: String(ACCURACY_TUNING.webcam.iou),
        augment_override: String(ACCURACY_TUNING.webcam.augment),
        smoothing_window: String(ACCURACY_TUNING.webcam.smoothing),
      })

      const result = await getJson(`/analyze-image?${params.toString()}`, {
        method: 'POST',
        body: formData,
      })

      setWebcamError('')
      setWebcamResult(result)
      if (result.persisted) {
        await refreshData()
      }
    } catch (err) {
      setWebcamError(err.message || 'Webcam analysis failed')
    } finally {
      webcamBusyRef.current = false
    }
  }, [getJson, refreshData, webcamMode, webcamPersist, webcamSelectedMode.imageMaxSide])

  const stopWebcam = useCallback(() => {
    if (webcamTimerRef.current) {
      window.clearInterval(webcamTimerRef.current)
      webcamTimerRef.current = null
    }

    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((track) => track.stop())
      webcamStreamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setWebcamActive(false)
  }, [])

  const startWebcam = useCallback(async () => {
    if (webcamActive || isWebcamStarting) {
      return
    }

    try {
      setIsWebcamStarting(true)
      setWebcamError('')

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Webcam is not supported in this browser or context. Use localhost/HTTPS and a modern browser.')
      }

      const constraintAttempts = [
        { video: { facingMode: { ideal: 'environment' } }, audio: false },
        { video: { facingMode: { ideal: 'user' } }, audio: false },
        { video: true, audio: false },
      ]

      let stream = null
      let lastError = null
      for (const constraints of constraintAttempts) {
        try {
          stream = await navigator.mediaDevices.getUserMedia(constraints)
          if (stream) break
        } catch (attemptErr) {
          lastError = attemptErr
        }
      }

      if (!stream) {
        throw lastError || new Error('Unable to access any available camera source')
      }

      webcamStreamRef.current = stream

      const videoElement = videoRef.current
      if (!videoElement) {
        throw new Error('Webcam preview is not ready')
      }

      videoElement.srcObject = stream
      await videoElement.play()

      setWebcamActive(true)
      webcamTimerRef.current = window.setInterval(() => {
        captureWebcamFrameAndAnalyze()
      }, WEBCAM_UPLOAD_INTERVAL_MS)

      await captureWebcamFrameAndAnalyze()
    } catch (err) {
      setWebcamError(formatWebcamStartupError(err))
      stopWebcam()
    } finally {
      setIsWebcamStarting(false)
    }
  }, [captureWebcamFrameAndAnalyze, isWebcamStarting, stopWebcam, webcamActive])

  useEffect(() => {
    return () => {
      stopWebcam()
    }
  }, [stopWebcam])

  return (
    <main className="app-shell">
      <div className="bg-glow bg-glow-a" />
      <div className="bg-glow bg-glow-b" />

      <header className="topbar panel">
        <div>
          <h1>Crowd Pulse Dashboard</h1>
          <p>Live crowd intelligence with 2-second auto-refresh and visual risk tracking.</p>
        </div>
        <div className="health-box">
          <span className={`health-dot ${healthConnected ? 'connected' : 'offline'}`} />
          <span>{healthConnected ? 'API Connected' : 'API Error'}</span>
        </div>
      </header>

      <section className="kpi-grid">
        <article className={`kpi-card panel density-${latestSeverity}`}>
          <h2>People Count</h2>
          <p className="kpi-value">{resolveCount(effectiveLatest)}</p>
        </article>

        <article className={`kpi-card panel density-${latestSeverity}`}>
          <h2>Density</h2>
          <p className={`kpi-value density-label ${latestSeverity}`}>{effectiveLatest?.density || 'LOW'}</p>
        </article>

        <article className="kpi-card panel">
          <h2>Prediction</h2>
          <p className="kpi-value small">{effectiveLatest?.prediction || '--'}</p>
        </article>

        <article className={`kpi-card panel ${hasAlert ? 'alert-card' : ''}`}>
          <h2>Alert</h2>
          <p className="kpi-value small">{effectiveLatest?.alert || 'No active alert'}</p>
        </article>

        <article className="kpi-card panel span-2">
          <h2>Timestamp</h2>
          <p className="kpi-value small mono">{formatDate(effectiveLatest?.timestamp)}</p>
        </article>
      </section>

      {error && <p className="global-error">{error}</p>}

      <section className="main-grid">
        <article className="panel chart-panel">
          <div className="panel-head">
            <h2>Crowd Count Over Time</h2>
            <span className="badge">{sortedRecords.length} points</span>
          </div>
          <div className="chart-wrap">
            <Line data={crowdChartData} options={chartOptions} />
          </div>
        </article>

        <article className="panel chart-panel">
          <div className="panel-head">
            <h2>Crowd Trend Graph</h2>
            <span className="badge subtle">Moving average</span>
          </div>
          <div className="chart-wrap">
            <Line data={trendChartData} options={chartOptions} />
          </div>
        </article>

        <article className="panel upload-panel">
          <div className="panel-head">
            <h2>Analyze Uploaded Image</h2>
            <span className="badge subtle">Accurate mode</span>
          </div>

          <form onSubmit={onAnalyzeImage} className="upload-form">
            <input
              type="file"
              accept="image/*"
              onChange={(event) => setSelectedImage(event.target.files?.[0] || null)}
              required
            />

            <label className="switch-row">
              <input
                type="checkbox"
                checked={persist}
                onChange={(event) => setPersist(event.target.checked)}
              />
              <span>Save result to DB</span>
            </label>

            <button className="btn" type="submit" disabled={isAnalyzing}>
              {isAnalyzing ? 'Analyzing...' : 'Analyze Image'}
            </button>
          </form>

          {previewUrl ? (
            <div className="preview-wrap">
              <h3>Upload Preview</h3>
              <img src={previewUrl} alt="Uploaded preview" className="preview-image" />
            </div>
          ) : null}

          {analyzeError ? <p className="inline-error">{analyzeError}</p> : null}

          <div className="analysis-results">
            <h3>Analysis Results</h3>
            {analysisResult ? (
              <div className={`result-grid density-${getSeverity(analysisResult.density)}`}>
                <div>
                  <span>People Count</span>
                  <strong>{resolveCount(analysisResult)}</strong>
                </div>
                <div>
                  <span>Density</span>
                  <strong>{analysisResult.density ?? '--'}</strong>
                </div>
                <div>
                  <span>Prediction</span>
                  <strong>{analysisResult.prediction ?? '--'}</strong>
                </div>
                <div>
                  <span>Alert</span>
                  <strong>{analysisResult.alert || 'None'}</strong>
                </div>
                <div>
                  <span>Alert Mechanism</span>
                  <strong>{resolveAlertMechanism(analysisResult)}</strong>
                </div>
                <div>
                  <span>Timestamp</span>
                  <strong>{formatDate(analysisResult.analyzed_at)}</strong>
                </div>
                <div>
                  <span>Persisted</span>
                  <strong>{analysisResult.persisted ? 'Yes' : 'No'}</strong>
                </div>
                <div>
                  <span>Detector</span>
                  <strong>Person Detection</strong>
                </div>
              </div>
            ) : (
              <p className="muted">Upload an image to see analysis output.</p>
            )}
          </div>

          <h2>Analyze Uploaded Video</h2>
          <form onSubmit={onAnalyzeVideo} className="upload-form">
            <input
              type="file"
              accept="video/*"
              onChange={(event) => setSelectedVideo(event.target.files?.[0] || null)}
              required
            />

            <button className="btn" type="submit" disabled={isVideoAnalyzing}>
              {isVideoAnalyzing ? 'Analyzing Video...' : 'Analyze Video'}
            </button>
          </form>

          {selectedVideo ? (
            <p className="muted upload-meta">
              Selected: <strong>{selectedVideo.name}</strong> ({(selectedVideo.size / (1024 * 1024)).toFixed(2)} MB)
            </p>
          ) : null}

          {videoError ? <p className="inline-error">{videoError}</p> : null}

          <div className="analysis-results">
            <h3>Video Summary</h3>
            {videoResult ? (
              <div className="result-grid">
                <div>
                  <span>Avg Count</span>
                  <strong>{videoResult.summary?.avg_count?.toFixed?.(2) ?? '--'}</strong>
                </div>
                <div>
                  <span>Max Count</span>
                  <strong>{videoResult.summary?.max_count ?? '--'}</strong>
                </div>
                <div>
                  <span>Min Count</span>
                  <strong>{videoResult.summary?.min_count ?? '--'}</strong>
                </div>
                <div>
                  <span>Sampled Frames</span>
                  <strong>{videoResult.video?.sampled_frames ?? '--'}</strong>
                </div>
                <div>
                  <span>Step Size</span>
                  <strong>{videoResult.video?.effective_sample_step ?? '--'}</strong>
                </div>
                <div>
                  <span>Last Prediction</span>
                  <strong>{videoResult.summary?.last_prediction ?? '--'}</strong>
                </div>
                <div>
                  <span>Alert</span>
                  <strong>{videoResult.summary?.last_alert || 'None'}</strong>
                </div>
                <div>
                  <span>Alert Mechanism</span>
                  <strong>{videoResult.summary?.last_alert_mechanism || 'none'}</strong>
                </div>
                <div>
                  <span>Timestamp</span>
                  <strong>{formatDate(videoResult.analyzed_at)}</strong>
                </div>
              </div>
            ) : (
              <p className="muted">Upload a video to get sampled analysis with fast processing.</p>
            )}
          </div>

          <hr className="section-divider" />

          <h2>Real Webcam Detection (Live)</h2>
          <p className="muted webcam-note">
            People count only, processed every {(WEBCAM_UPLOAD_INTERVAL_MS / 1000).toFixed(0)} seconds.
          </p>
          <div className="webcam-controls">
            <button
              className="btn"
              type="button"
              onClick={webcamActive ? stopWebcam : startWebcam}
              disabled={isWebcamStarting}
            >
              {webcamActive ? 'Stop Webcam' : isWebcamStarting ? 'Starting Webcam...' : 'Start Webcam'}
            </button>

            <button
              className="ghost-btn"
              type="button"
              onClick={captureWebcamFrameAndAnalyze}
              disabled={!webcamActive}
            >
              Analyze Current Frame
            </button>

            <label className="switch-row">
              <input
                type="checkbox"
                checked={webcamPersist}
                onChange={(event) => setWebcamPersist(event.target.checked)}
              />
              <span>Save webcam points to graph/table</span>
            </label>
          </div>

          <div className="webcam-preview-wrap">
            <video ref={videoRef} className="webcam-video" autoPlay muted playsInline />
            <canvas ref={canvasRef} className="hidden-canvas" />
          </div>

          {webcamError ? <p className="inline-error">{webcamError}</p> : null}

          <div className="analysis-results">
            <h3>Webcam Result</h3>
            {webcamResult ? (
              <div className={`result-grid density-${getSeverity(webcamResult.density)}`}>
                <div>
                  <span>People Count</span>
                  <strong>{resolveDetectedPeople(webcamResult)}</strong>
                </div>
                <div>
                  <span>Density</span>
                  <strong>{webcamResult.density ?? '--'}</strong>
                </div>
                <div>
                  <span>Prediction</span>
                  <strong>{webcamResult.prediction ?? '--'}</strong>
                </div>
                <div>
                  <span>Alert</span>
                  <strong>{webcamResult.alert || 'None'}</strong>
                </div>
                <div>
                  <span>Alert Mechanism</span>
                  <strong>{resolveAlertMechanism(webcamResult)}</strong>
                </div>
                <div>
                  <span>Timestamp</span>
                  <strong>{formatDate(webcamResult.analyzed_at)}</strong>
                </div>
                <div>
                  <span>Persisted</span>
                  <strong>{webcamResult.persisted ? 'Yes' : 'No'}</strong>
                </div>
              </div>
            ) : (
              <p className="muted">Start webcam to get live detection with timestamps.</p>
            )}
          </div>
        </article>
      </section>

      <section className="panel table-panel">
        <div className="panel-head">
          <h2>Recent Records (Newest First, up to 100)</h2>
          <button className="ghost-btn" onClick={refreshData}>
            Refresh Now
          </button>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Count</th>
                <th>Density</th>
                <th>Prediction</th>
                <th>Alert</th>
              </tr>
            </thead>
            <tbody>
              {recentRows.map((item) => (
                <tr key={item.id} className={item.alert ? 'table-alert' : ''}>
                  <td>{formatDate(item.timestamp)}</td>
                  <td>{item.count}</td>
                  <td>
                    <span className={`density-badge ${getSeverity(item.density)}`}>{item.density}</span>
                  </td>
                  <td>{item.prediction}</td>
                  <td>{item.alert ? <span className="alert-pill">{item.alert}</span> : 'None'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  )
}

export default App
