import React, { useState } from 'react';
import Welcome from './components/Welcome.jsx';
import IpipTest from './components/IpipTest.jsx';
import OceanTest from './components/OceanTest.jsx';
import ThankYou from './components/ThankYou.jsx';
import { IPIP_ITEMS, IPIP_OPTIONS, scoreIpipAnswers } from './data/ipip.js';
import { OCEAN_SHORT_ITEMS } from './data/ocean.js';

export default function App() {
  const [stage, setStage] = useState('welcome');
  const [name, setName] = useState('');
  const [ipipAnswers, setIpipAnswers] = useState({});
  const [savedFilename, setSavedFilename] = useState('');
  const [saveError, setSaveError] = useState('');

  const handleNameSubmit = (n) => {
    setName(n);
    setStage('ipip');
    window.scrollTo(0, 0);
  };

  const handleIpipSubmit = (answers) => {
    setIpipAnswers(answers);
    setStage('ocean');
    window.scrollTo(0, 0);
  };

  const handleOceanSubmit = async (oceanAnswers) => {
    const rows = [];

    for (const item of IPIP_ITEMS) {
      const v = ipipAnswers[item.id];
      const opt = IPIP_OPTIONS.find((o) => o.value === v);
      rows.push({
        section: 'ipip',
        item_id: `IPIP_${String(item.id).padStart(2, '0')}`,
        question: item.text,
        answer: opt ? opt.label : '',
      });
    }

    for (const item of OCEAN_SHORT_ITEMS) {
      const choice = oceanAnswers[item.item_id];
      const txt = choice === 'A' ? item.option_A : item.option_B;
      rows.push({
        section: 'ocean',
        item_id: item.item_id,
        question: item.scenario_prompt,
        answer: txt || '',
      });
    }

    try {
      const res = await fetch('/api/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name, rows }),
      });
      const data = await res.json();
      if (data.ok) {
        setSavedFilename(data.filename || '');
      } else {
        setSaveError(data.error || 'Could not save responses.');
      }
    } catch (err) {
      setSaveError(String(err));
    }
    setStage('done');
    window.scrollTo(0, 0);
  };

  return (
    <div className="app">
      {stage === 'welcome' && <Welcome onSubmit={handleNameSubmit} />}
      {stage === 'ipip' && (
        <IpipTest name={name} onSubmit={handleIpipSubmit} />
      )}
      {stage === 'ocean' && (
        <OceanTest name={name} onSubmit={handleOceanSubmit} />
      )}
      {stage === 'done' && (
        <ThankYou
          name={name}
          filename={savedFilename}
          error={saveError}
          scores={scoreIpipAnswers(ipipAnswers)}
        />
      )}
    </div>
  );
}
