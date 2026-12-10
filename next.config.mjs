// Build connect-src dynamically to allow local dev backend
const PRODUCTION_API = 'https://paper2code-1-81y5.onrender.com';
const apiUrl = process.env.NEXT_PUBLIC_API_URL || '';
const connectSrcOrigins = new Set([
  "'self'",
  PRODUCTION_API,
  'https://observablehq.com',
  'https://us.i.posthog.com',
]);
if (apiUrl) connectSrcOrigins.add(apiUrl);

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  distDir: '.next',
  pageExtensions: ['ts', 'tsx', 'js', 'jsx'],
  transpilePackages: ['@dagrejs/dagre', '@dagrejs/graphlib'],
  headers: async () => {
    return [
      {
        source: '/:path*',
        headers: [
          {
            key: 'X-Content-Type-Options',
            value: 'nosniff',
          },
          {
            key: 'X-Frame-Options',
            value: 'DENY',
          },
          {
            key: 'X-XSS-Protection',
            value: '1; mode=block',
          },
          {
            key: 'Strict-Transport-Security',
            value: 'max-age=63072000; includeSubDomains; preload',
          },
          {
            key: 'Referrer-Policy',
            value: 'strict-origin-when-cross-origin',
          },
          {
            key: 'Permissions-Policy',
            value: 'camera=(), microphone=(), geolocation=()',
          },
          {
            key: 'Content-Security-Policy',
            value: [
              "default-src 'self'",
              "script-src 'self' 'unsafe-inline' 'unsafe-eval' blob: https://cdn.jsdelivr.net",
              "style-src 'self' 'unsafe-inline'",
              "worker-src blob: 'self'",
              // Allow images from self, data URIs, CDNs (Lottie, diagrams)
              "img-src 'self' data: blob: https://assets.lottiefiles.com https://assets9.lottiefiles.com",
              // data: is for the Monaco editor's inlined codicon icon font
              "font-src 'self' data: https://cdn.jsdelivr.net",
              // API calls to backend + Observable + PostHog
              `connect-src ${Array.from(connectSrcOrigins).join(' ')}`,
              // YouTube and Observable iframe embeds
              "frame-src https://www.youtube.com https://www.youtube-nocookie.com https://observablehq.com",
              // This page must not be framed (XFO already set above)
              "frame-ancestors 'none'",
            ].join('; '),
          },
        ],
      },
    ]
  },
};

import { withSentryConfig } from '@sentry/nextjs/config';

const sentryBuildConfigured = Boolean(
  process.env.SENTRY_ORG &&
  process.env.SENTRY_PROJECT &&
  process.env.SENTRY_AUTH_TOKEN
);

// The Sentry build plugin performs source-map instrumentation and upload work.
// Run it only when a deployment has the complete upload configuration; local
// and CI content-validation builds should use the normal Next.js pipeline.
export default sentryBuildConfigured
  ? withSentryConfig(nextConfig, {
      silent: true,
      org: process.env.SENTRY_ORG,
      project: process.env.SENTRY_PROJECT,
      authToken: process.env.SENTRY_AUTH_TOKEN,
      widenClientFileUpload: true,
      hideSourceMaps: true,
    })
  : nextConfig;
