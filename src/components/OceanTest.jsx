import React, { useState, useMemo, useRef } from 'react';
import { OCEAN_SHORT_ITEMS, OCEAN_INSTRUCTION } from '../data/ocean.js';

export default function OceanTest({ name, onSubmit }) {
  const [answers, setAnswers] = useState({});
  const completed = Object.keys(answers).length;
  const total = OCEAN_SHORT_ITEMS.length;
  const allDone = completed === total;
  const firstUnansweredRef = useRef(null);

  const firstUnansweredId = useMemo(() => {
    const item = OCEAN_SHORT_ITEMS.find((it) => answers[it.item_id] == null);
    return item ? item.item_id : null;
  }, [answers]);

  const choose = (itemId, ab) => {
    setAnswers((a) => ({ ...a, [itemId]: ab }));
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
          <div className="step-id">part two</div>
          <div className="step-title">which feels more like you</div>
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
        <p className="page-instruction">{OCEAN_INSTRUCTION}</p>

        <div className="ocean-list">
          {OCEAN_SHORT_ITEMS.map((item, idx) => {
            const isAnswered = answers[item.item_id] != null;
            const isFirstUnanswered = firstUnansweredId === item.item_id;
            return (
              <div
                key={item.item_id}
                ref={isFirstUnanswered ? firstUnansweredRef : null}
                className={`ocean-item ${isAnswered ? 'answered' : ''}`}
              >
                <div className="ocean-num">
                  {String(idx + 1).padStart(2, '0')} / {total}
                </div>
                <div className="ocean-prompt">{item.scenario_prompt}</div>
                <div className="ocean-options">
                  <button
                    type="button"
                    className={`ocean-card ${
                      answers[item.item_id] === 'A' ? 'selected' : ''
                    }`}
                    onClick={() => choose(item.item_id, 'A')}
                  >
                    <span className="card-letter">A</span>
                    <span className="card-text">{item.option_A}</span>
                  </button>
                  <button
                    type="button"
                    className={`ocean-card ${
                      answers[item.item_id] === 'B' ? 'selected' : ''
                    }`}
                    onClick={() => choose(item.item_id, 'B')}
                  >
                    <span className="card-letter">B</span>
                    <span className="card-text">{item.option_B}</span>
                  </button>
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
            {allDone ? 'submit' : `${total - completed} unanswered`}
          </button>
        </div>
      </main>
    </div>
  );
}
