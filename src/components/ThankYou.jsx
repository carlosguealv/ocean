import React, { useEffect, useRef } from 'react';
import confetti from 'canvas-confetti';

export default function ThankYou({ name, filename, error, scores = [] }) {
  const fired = useRef(false);

  useEffect(() => {
    if (fired.current) return;
    fired.current = true;
    const palette = ['#0a0a0a', '#3a3a3a', '#888888', '#cccccc', '#ffffff'];
    const end = Date.now() + 2800;
    const tick = () => {
      confetti({
        particleCount: 5,
        angle: 60,
        spread: 60,
        startVelocity: 45,
        origin: { x: 0, y: 0.7 },
        colors: palette,
        scalar: 0.9,
      });
      confetti({
        particleCount: 5,
        angle: 120,
        spread: 60,
        startVelocity: 45,
        origin: { x: 1, y: 0.7 },
        colors: palette,
        scalar: 0.9,
      });
      if (Date.now() < end) requestAnimationFrame(tick);
    };
    tick();
    setTimeout(() => {
      confetti({
        particleCount: 80,
        spread: 90,
        origin: { y: 0.5 },
        colors: palette,
      });
    }, 250);
  }, []);

  return (
    <div className="page thanks-page">
      <div className="thanks-inner">
        <h1 className="thanks">
          thank you{name ? `, ${name.toLowerCase()}` : ''}.
        </h1>
        <p className="thanks-sub">your responses have been recorded.</p>

        <div className="results-wrap">
          <div className="cat-wrap">
            <img src="/cat.jpg" alt="" className="cat" />
          </div>

          <section className="score-card" aria-label="IPIP-50 score breakdown">
            <p className="score-kicker">ipip-50 breakdown</p>
            <h2 className="score-title">your ipip-50 scores</h2>
            <p className="score-note">
              scored using the IPIP key: direct items keep 1-5, reverse-keyed
              items use 5-1.
            </p>
            <div className="score-list">
              {scores.map((score) => (
                <div className="score-row" key={score.key}>
                  <div>
                    <div className="score-name">{score.name}</div>
                    <div className="score-avg">
                      avg {score.average.toFixed(1)} / 5
                    </div>
                  </div>
                  <div className="score-value">
                    {score.score} / {score.max}
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>

        {filename && (
          <p className="filename">saved → responses/{filename}</p>
        )}
        {error && (
          <p className="filename error">could not save: {error}</p>
        )}
      </div>
    </div>
  );
}
