import React, { useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import Webcam from 'react-webcam';
import axios from 'axios';
import { FaHome, FaVideo, FaCamera, FaUpload, FaStop, FaPlay } from 'react-icons/fa';
import './DetectionPage.css';

const API_URL = 'http://localhost:5000/api';

const DetectionPage = () => {
  const navigate = useNavigate();
  const webcamRef = useRef(null);
  const [mode, setMode] = useState('upload'); // 'upload' or 'webcam'
  const [isDetecting, setIsDetecting] = useState(false);
  const [videoFile, setVideoFile] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [confidence, setConfidence] = useState(0.25);
  const [webcamImage, setWebcamImage] = useState(null);
  const [detectionInterval, setDetectionInterval] = useState(null);
  const [vehicleCount, setVehicleCount] = useState(0);
  const [accidentCount, setAccidentCount] = useState(0);
  const [fps, setFps] = useState(0);
  const [webcamReady, setWebcamReady] = useState(false);

  // Handle video file upload
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setVideoFile(file);
      setResults(null);
      setError(null);
    }
  };

  // Process uploaded video
  const handleVideoUpload = async () => {
    if (!videoFile) {
      setError('Please select a video file');
      return;
    }

    setLoading(true);
    setError(null);
    setResults(null);

    const formData = new FormData();
    formData.append('video', videoFile);
    formData.append('confidence', confidence);

    try {
      const response = await axios.post(`${API_URL}/detect/video`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setResults(response.data);
      
      // Send alerts if accidents detected
      if (response.data.total_accidents > 0) {
        await sendAlerts(response.data.total_accidents);
      }
    } catch (err) {
      setError(err.response?.data?.error || 'Error processing video');
    } finally {
      setLoading(false);
    }
  };

  // Start webcam detection
  const startWebcamDetection = () => {
    setIsDetecting(true);
    setError(null);
  };

  // Stop webcam detection
  const stopWebcamDetection = () => {
    setIsDetecting(false);
  };

  // Send emergency alerts
  const sendAlerts = async (accidentCount) => {
    try {
      await axios.post(`${API_URL}/alerts/send`, {
        location: 'Current Location',
        severity: 'High',
        confidence: confidence,
      });
    } catch (err) {
      console.error('Alert error:', err);
    }
  };

  return (
    <div className="detection-page">
      {/* Header */}
      <header className="detection-header">
        <div className="header-content">
          <h1>🚨 Accident Detection</h1>
          <button className="btn btn-secondary" onClick={() => navigate('/')}>
            <FaHome /> Home
          </button>
        </div>
      </header>

      {/* Main Content */}
      <div className="detection-container">
        {/* Mode Selection */}
        <div className="mode-selector">
          <button
            className={`mode-btn ${mode === 'upload' ? 'active' : ''}`}
            onClick={() => {
              setMode('upload');
              stopWebcamDetection();
            }}
          >
            <FaVideo /> Video Upload
          </button>
          <button
            className={`mode-btn ${mode === 'webcam' ? 'active' : ''}`}
            onClick={() => {
              setMode('webcam');
              setResults(null);
            }}
          >
            <FaCamera /> Live Webcam
          </button>
        </div>

        {/* Settings */}
        <div className="settings-panel">
          <label>
            Detection Confidence: {(confidence * 100).toFixed(0)}%
            <input
              type="range"
              min="0.1"
              max="1"
              step="0.05"
              value={confidence}
              onChange={(e) => setConfidence(parseFloat(e.target.value))}
            />
          </label>
        </div>

        {/* Video Upload Mode */}
        {mode === 'upload' && (
          <div className="upload-section">
            <div className="upload-card">
              <FaUpload className="upload-icon" />
              <h3>Upload Video File</h3>
              <p>Supported formats: MP4, AVI, MOV, MKV</p>
              <input
                type="file"
                accept="video/*"
                onChange={handleFileChange}
                id="video-upload"
                style={{ display: 'none' }}
              />
              <label htmlFor="video-upload" className="btn btn-primary">
                Choose Video
              </label>
              {videoFile && (
                <div className="file-info">
                  <p>Selected: {videoFile.name}</p>
                  <button
                    className="btn btn-primary"
                    onClick={handleVideoUpload}
                    disabled={loading}
                  >
                    {loading ? 'Processing...' : 'Analyze Video'}
                  </button>
                </div>
              )}
            </div>

            {loading && (
              <div className="loading-section">
                <div className="spinner"></div>
                <p>Processing video... This may take a few moments.</p>
              </div>
            )}

            {error && (
              <div className="alert alert-danger">
                {error}
              </div>
            )}

            {results && (
              <div className="results-section">
                <h2>Detection Results</h2>
                
                <div className="stats-grid">
                  <div className="stat-card">
                    <h3>{results.total_frames}</h3>
                    <p>Total Frames</p>
                  </div>
                  <div className="stat-card">
                    <h3>{results.accident_frames}</h3>
                    <p>Frames with Accidents</p>
                  </div>
                  <div className="stat-card">
                    <h3>{results.total_accidents}</h3>
                    <p>Total Accidents</p>
                  </div>
                  <div className="stat-card">
                    <h3>{((results.accident_frames / results.total_frames) * 100).toFixed(1)}%</h3>
                    <p>Detection Rate</p>
                  </div>
                </div>

                {results.total_accidents > 0 && (
                  <div className="alert alert-danger">
                    ⚠️ ACCIDENT DETECTED! Emergency alerts have been sent.
                  </div>
                )}

                {results.alerts && results.alerts.length > 0 && (
                  <div className="alerts-section">
                    <h3>Emergency Alerts Sent</h3>
                    <div className="alerts-grid">
                      {results.alerts.map((alert, index) => (
                        <div key={index} className="alert-card">
                          <h4>{alert.recipient}</h4>
                          <p><strong>Contact:</strong> {alert.contact}</p>
                          <p><strong>Status:</strong> {alert.status}</p>
                          <p><strong>Time:</strong> {alert.timestamp}</p>
                          {alert.response_time && (
                            <p><strong>ETA:</strong> {alert.response_time}</p>
                          )}
                          {alert.eta && (
                            <p><strong>ETA:</strong> {alert.eta}</p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {results.video_data && (
                  <div className="video-result">
                    <h3>Processed Video</h3>
                    <video
                      controls
                      src={`data:video/mp4;base64,${results.video_data}`}
                      style={{ width: '100%', maxWidth: '800px', borderRadius: '10px' }}
                    />
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Webcam Mode */}
        {mode === 'webcam' && (
          <div className="webcam-section">
            <div className="info-banner">
              <p>🚗 Green boxes = Vehicles detected | 🚨 Red boxes = Accidents detected</p>
            </div>

            <div className="webcam-container">
              {isDetecting ? (
                <div className="detection-feed">
                  <img 
                    src={`${API_URL}/video_feed`} 
                    alt="Live Detection" 
                    className="webcam-feed"
                    style={{ width: '100%', height: 'auto' }}
                  />
                  <div className="detection-overlay">
                    <div className="detection-stats">
                      <div className="stat-badge live-indicator">
                        🔴 LIVE DETECTION
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="webcam-placeholder">
                  <FaCamera style={{ fontSize: '4rem', color: '#667eea', marginBottom: '20px' }} />
                  <h3>Click "Start Live Detection" to begin</h3>
                  <p>Real-time vehicle and accident detection with motion analysis</p>
                </div>
              )}
            </div>

            <div className="webcam-controls">
              {!isDetecting ? (
                <button
                  className="btn btn-primary btn-large"
                  onClick={startWebcamDetection}
                >
                  <FaPlay /> Start Live Detection
                </button>
              ) : (
                <button
                  className="btn btn-danger btn-large"
                  onClick={stopWebcamDetection}
                >
                  <FaStop /> Stop Detection
                </button>
              )}
            </div>

            {isDetecting && (
              <div className="alert alert-info">
                🔴 Live detection in progress... Monitoring for vehicles and accidents simultaneously.
              </div>
            )}

            {accidentCount > 0 && isDetecting && (
              <div className="alert alert-danger">
                ⚠️ ACCIDENT DETECTED! Emergency services will be notified.
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default DetectionPage;
