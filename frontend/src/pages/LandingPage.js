import React from 'react';
import { useNavigate } from 'react-router-dom';
import { FaVideo, FaCamera, FaShieldAlt, FaBolt, FaChartLine, FaClock } from 'react-icons/fa';
import './LandingPage.css';

const LandingPage = () => {
  const navigate = useNavigate();

  return (
    <div className="landing-page">
      {/* Hero Section */}
      <section className="hero">
        <div className="hero-content">
          <div className="hero-badge">
            <FaShieldAlt /> AI-Powered Safety
          </div>
          <h1 className="hero-title">
            Accident Detection System
          </h1>
          <p className="hero-subtitle">
            Real-time AI-powered accident detection with instant emergency alerts
          </p>
          <div className="hero-buttons">
            <button className="btn btn-primary btn-large" onClick={() => navigate('/detect')}>
              <FaVideo /> Start Detection
            </button>
            <button className="btn btn-secondary btn-large">
              Learn More
            </button>
          </div>
          <div className="hero-stats">
            <div className="stat">
              <h3>98.5%</h3>
              <p>Accuracy</p>
            </div>
            <div className="stat">
              <h3>&lt;1s</h3>
              <p>Response Time</p>
            </div>
            <div className="stat">
              <h3>24/7</h3>
              <p>Monitoring</p>
            </div>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section className="features">
        <div className="container">
          <h2 className="section-title">Powerful Features</h2>
          <p className="section-subtitle">Everything you need for comprehensive accident detection</p>
          
          <div className="features-grid">
            <div className="feature-card">
              <div className="feature-icon">
                <FaVideo />
              </div>
              <h3>Video Upload</h3>
              <p>Upload traffic camera or dashcam footage for instant analysis</p>
            </div>

            <div className="feature-card">
              <div className="feature-icon">
                <FaCamera />
              </div>
              <h3>Live Webcam</h3>
              <p>Real-time detection using your webcam or connected cameras</p>
            </div>

            <div className="feature-card">
              <div className="feature-icon">
                <FaBolt />
              </div>
              <h3>Instant Alerts</h3>
              <p>Automatic notifications to police and emergency services</p>
            </div>

            <div className="feature-card">
              <div className="feature-icon">
                <FaChartLine />
              </div>
              <h3>Analytics</h3>
              <p>Detailed statistics and detection reports</p>
            </div>

            <div className="feature-card">
              <div className="feature-icon">
                <FaClock />
              </div>
              <h3>24/7 Monitoring</h3>
              <p>Continuous surveillance with no downtime</p>
            </div>

            <div className="feature-card">
              <div className="feature-icon">
                <FaShieldAlt />
              </div>
              <h3>High Accuracy</h3>
              <p>YOLOv8 AI model trained on 3200+ accident scenarios</p>
            </div>
          </div>
        </div>
      </section>

      {/* How It Works Section */}
      <section className="how-it-works">
        <div className="container">
          <h2 className="section-title">How It Works</h2>
          <div className="steps">
            <div className="step">
              <div className="step-number">1</div>
              <h3>Upload or Stream</h3>
              <p>Upload video files or connect your webcam for live monitoring</p>
            </div>
            <div className="step-arrow">→</div>
            <div className="step">
              <div className="step-number">2</div>
              <h3>AI Analysis</h3>
              <p>YOLOv8 AI model analyzes each frame for accident detection</p>
            </div>
            <div className="step-arrow">→</div>
            <div className="step">
              <div className="step-number">3</div>
              <h3>Auto Alert</h3>
              <p>Instant alerts sent to police stations and hospitals</p>
            </div>
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="cta">
        <div className="cta-content">
          <h2>Ready to Get Started?</h2>
          <p>Start detecting accidents with AI-powered technology</p>
          <button className="btn btn-primary btn-large" onClick={() => navigate('/detect')}>
            Launch Detection System
          </button>
        </div>
      </section>

      {/* Footer */}
      <footer className="footer">
        <div className="container">
          <p>&copy; 2024 Accident Detection System. Powered by YOLOv8 AI.</p>
        </div>
      </footer>
    </div>
  );
};

export default LandingPage;
