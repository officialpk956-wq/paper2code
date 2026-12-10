import nextVitals from 'eslint-config-next/core-web-vitals';
import nextTs from 'eslint-config-next/typescript';
export default [...nextVitals, ...nextTs, { rules: { 'react-hooks/exhaustive-deps': 'warn', '@next/next/no-img-element': 'warn', 'no-console': ['warn', { allow: ['warn', 'error'] }] } }, { files: ['**/__tests__/**/*.{ts,tsx}', '**/*.test.{ts,tsx}'], rules: { '@typescript-eslint/no-require-imports': 'off' } }];
