'use client';

import { useState } from 'react';

type Props = {
  filename: string;
  onSubmit: (shape: number[]) => void;
  onCancel: () => void;
  disabled?: boolean;
};

/**
 * Shown after the user picks a .pt / .pth file.
 * Collects the input tensor shape (spatial dims, no batch) before we
 * send the file to the E2B sandbox.
 *
 * WHY: torch.fx.symbolic_trace needs a dummy input tensor to run the forward
 * pass for shape inference. We can't guess the shape from the weights alone.
 */
export default function InputShapeForm({ filename, onSubmit, onCancel, disabled }: Props) {
  const [raw, setRaw] = useState('3, 224, 224');
  const [err, setErr] = useState('');

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const parsed = raw
      .split(',')
      .map((s) => parseInt(s.trim(), 10));

    if (parsed.some((n) => isNaN(n) || n <= 0)) {
      setErr('Enter positive integers separated by commas, e.g. 3, 224, 224');
      return;
    }
    if (parsed.length < 1 || parsed.length > 4) {
      setErr('Shape must have 1–4 dimensions');
      return;
    }
    setErr('');
    onSubmit(parsed);
  }

  return (
    <form
      onSubmit={handleSubmit}
      style={{
        marginTop: 24,
        padding: '18px 20px',
        background: '#262421',
        border: '1px solid #3B3833',
        borderRadius: 4,
        display: 'flex',
        flexDirection: 'column',
        gap: 14,
      }}
    >
      {/* File badge */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <span style={{
          fontSize: 9,
          fontFamily: 'monospace',
          color: '#C1844E',
          background: 'rgba(193,132,78,0.1)',
          border: '1px solid rgba(193,132,78,0.2)',
          padding: '2px 8px',
          borderRadius: 2,
          letterSpacing: '0.06em',
        }}>
          PyTorch
        </span>
        <span style={{ fontSize: 12, color: '#8D877C', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 260 }}>
          {filename}
        </span>
      </div>

      {/* Shape input */}
      <div>
        <label style={{ fontSize: 11, color: '#8D877C', display: 'block', marginBottom: 6 }}>
          Input tensor shape{' '}
          <span style={{ color: '#787269' }}>(spatial dims, batch=1 added automatically)</span>
        </label>
        <input
          value={raw}
          onChange={(e) => { setRaw(e.target.value); setErr(''); }}
          disabled={disabled}
          placeholder="3, 224, 224"
          style={{
            width: '100%',
            background: '#211F1C',
            border: `1px solid ${err ? 'rgba(207,111,102,0.5)' : '#3B3833'}`,
            borderRadius: 3,
            padding: '7px 10px',
            fontSize: 13,
            fontFamily: 'monospace',
            color: '#F0EDE7',
            outline: 'none',
            boxSizing: 'border-box',
          }}
        />
        {err && (
          <p style={{ fontSize: 11, color: '#CF6F66', marginTop: 5 }}>{err}</p>
        )}
      </div>

      {/* Presets */}
      <div>
        <p style={{ fontSize: 10, color: '#524E48', marginBottom: 6, letterSpacing: '0.05em' }}>
          COMMON PRESETS
        </p>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              disabled={disabled}
              onClick={() => { setRaw(p.shape); setErr(''); }}
              style={{
                fontSize: 11,
                color: raw === p.shape ? '#D4825E' : '#8D877C',
                background: raw === p.shape ? 'rgba(212,130,94,0.08)' : 'transparent',
                border: `1px solid ${raw === p.shape ? 'rgba(212,130,94,0.3)' : '#3B3833'}`,
                borderRadius: 2,
                padding: '3px 10px',
                cursor: 'pointer',
                transition: 'all 0.1s',
              }}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Slowness warning */}
      <p style={{ fontSize: 11, color: '#787269', lineHeight: 1.5 }}>
        <span style={{ color: '#D2A64A' }}>Note:</span> PyTorch parsing runs in an isolated sandbox.
        The first run may take 2–4 min if torch is not pre-installed in the template.
        Subsequent runs are faster.
      </p>

      {/* Actions */}
      <div style={{ display: 'flex', gap: 8 }}>
        <button
          type="submit"
          disabled={disabled}
          style={{
            flex: 1,
            padding: '8px 0',
            background: disabled ? '#2D2B28' : '#D4825E',
            color: disabled ? '#787269' : '#F3F0EC',
            border: 'none',
            borderRadius: 3,
            fontSize: 13,
            fontWeight: 600,
            cursor: disabled ? 'default' : 'pointer',
            transition: 'background 0.1s',
          }}
        >
          {disabled ? 'Parsing…' : 'Parse Model'}
        </button>
        <button
          type="button"
          onClick={onCancel}
          disabled={disabled}
          style={{
            padding: '8px 16px',
            background: 'none',
            color: '#8D877C',
            border: '1px solid #3B3833',
            borderRadius: 3,
            fontSize: 13,
            cursor: disabled ? 'default' : 'pointer',
          }}
        >
          Cancel
        </button>
      </div>
    </form>
  );
}

const PRESETS = [
  { label: 'ImageNet (3×224×224)', shape: '3, 224, 224' },
  { label: 'Small (3×128×128)',    shape: '3, 128, 128' },
  { label: 'Grayscale (1×28×28)', shape: '1, 28, 28' },
  { label: '1-D (512,)',          shape: '512' },
];
