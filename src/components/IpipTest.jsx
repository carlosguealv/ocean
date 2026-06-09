import React, { useState, useMemo, useRef, useEffect } from 'react';
import { IPIP_ITEMS, IPIP_OPTIONS, IPIP_INSTRUCTION } from '../data/ipip.js';

export default function IpipTest({ name, onSubmit }) {
  const [answers, setAnswers] = useState({});
  const completed = Object.keys(answers).length;
  const total = IPIP_ITEMS.length;
  const allDone = completed === total;
  const firstUnansweredRef = useRef(null);

  const firstUnansweredId = useMemo(() => {
    const item = IPIP_ITEMS.find((it) => answers[it.id] == null);
    return item ? item.id : null;
  }, [answers]);

  const choose = (itemId, value) => {
    setAnswers((a) => ({ ...a, [itemId]: value }));
  };

  const handleSubmit = () => {
    if (allDone) {
      onSubmit(answers);
    } else if (firstUnansweredRef.current) {
      firstUnansweredRef.current.scrollIntoView({
        behavior: 'smooth',
        block: 'center',
      });
    }
  };

  return (
    <div className="page-shell">
      <header className="page-header">
        <div className="page-header-inner">
          <div className="step-id">part one</div>
          <div className="step-title">describe yourself</div>
          <div className="progress" aria-hidden="true">
            <div
              className="progress-bar"
              style={{ width: `${(completed / total) * 100}%` }}
            />
          </div>
          <div className="progress-text">
            {completed} / {total}
          </div>
        </div>
      </header>

      <main className="page-content">
        <p className="page-instruction">{IPIP_INSTRUCTION}</p>

        <div className="scale-key">
          {IPIP_OPTIONS.map((o) => (
            <span key={o.value} className="scale-key-item">
              {o.value}. {o.label.toLowerCase()}
            </span>
          ))}
        </div>

        <div className="ipip-list">
          {IPIP_ITEMS.map((item, idx) => {
            const isAnswered = answers[item.id] != null;
            const isFirstUnanswered = firstUnansweredId === item.id;
            return (
              <div
                key={item.id}
                ref={isFirstUnanswered ? firstUnansweredRef : null}
                className={`ipip-item ${isAnswered ? 'answered' : ''}`}
              >
                <div className="ipip-item-text">
                  <span className="ipip-num">{idx + 1}</span>
                  <span className="ipip-statement">{item.text}</span>
                </div>
                <div className="ipip-options" role="radiogroup" aria-label={item.text}>
                  {IPIP_OPTIONS.map((opt) => {
                    const selected = answers[item.id] === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        className={`opt ${selected ? 'selected' : ''}`}
                        onClick={() => choose(item.id, opt.value)}
                      >
                        <span className="opt-dot" />
                        <span className="opt-label">{opt.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>

        <div className="actions">
          <button
            className="btn primary"
            onClick={handleSubmit}
            disabled={!allDone}
          >
            {allDone ? 'continue' : `${total - completed} unanswered`}
          </button>
        </div>
      </main>
    </div>
  );
}
