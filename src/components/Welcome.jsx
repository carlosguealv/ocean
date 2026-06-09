import React, { useState } from 'react';

export default function Welcome({ onSubmit }) {
  const [name, setName] = useState('');
  const trimmed = name.trim();

  return (
    <div className="page welcome">
      <div className="welcome-inner">
        <div className="brand-mark">·</div>
        <h1 className="title">OCEAN Test</h1>
        <p className="subtitle">a short personality study</p>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (trimmed) onSubmit(trimmed);
          }}
        >
          <input
            autoFocus
            className="name-input"
            placeholder="your name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={64}
          />
          <button
            type="submit"
            className="btn primary"
            disabled={!trimmed}
          >
            begin
          </button>
        </form>

        <p className="welcome-foot">
          two short questionnaires · about 10 minutes
        </p>
      </div>
    </div>
  );
}
