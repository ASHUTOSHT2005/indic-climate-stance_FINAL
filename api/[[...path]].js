/**
 * Vercel serverless catch-all proxy:  /api/*  →  MODEL_API_URL/*
 *
 * The 1.1 GB XLM-R model cannot run inside Vercel functions (50 MB limit),
 * so these functions simply forward every API call to the Hugging Face
 * Space that serves the real model.
 *
 * Setup (one-time):
 *   Vercel Dashboard → Project → Settings → Environment Variables
 *     MODEL_API_URL = https://<your-username>-<space-name>.hf.space
 *
 * Supported endpoints (forwarded 1:1 to the Space):
 *   GET  /api/health
 *   POST /api/predict          { "text": "..." }
 *   POST /api/batch_predict    { "texts": ["...", ...] }
 *   POST /api/predict_csv      multipart form-data
 */

import { Readable } from 'node:stream';

export const maxDuration = 60;

const BACKEND = (process.env.MODEL_API_URL || '').replace(/\/+$/, '');

// Headers that must not be forwarded in either direction
const SKIP_HEADERS = new Set([
  'host',
  'connection',
  'keep-alive',
  'transfer-encoding',
  'upgrade',
  'content-length',
  'accept-encoding',
  'content-encoding',
]);

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

export default async function handler(req, res) {
  // Same-origin proxy needs no CORS, but allow all in case the frontend
  // is ever served from another origin.
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');

  if (req.method === 'OPTIONS') {
    res.statusCode = 204;
    return res.end();
  }

  if (!BACKEND || BACKEND.includes('your-username')) {
    res.statusCode = 503;
    res.setHeader('Content-Type', 'application/json');
    return res.end(
      JSON.stringify({
        detail:
          'Backend not configured. Set the MODEL_API_URL environment variable in Vercel to your Hugging Face Space URL, e.g. https://your-username-stance-classifier.hf.space — see DEPLOY.md.',
      })
    );
  }

  // "/api/health?x=1" → "<backend>/health?x=1"
  const forwardPath = (req.url || '/').replace(/^\/api/, '') || '/';
  const target = `${BACKEND}${forwardPath}`;

  const headers = {};
  for (const [key, value] of Object.entries(req.headers)) {
    if (value === undefined || SKIP_HEADERS.has(key.toLowerCase())) continue;
    headers[key] = Array.isArray(value) ? value.join(', ') : value;
  }

  try {
    const hasBody = req.method !== 'GET' && req.method !== 'HEAD';
    const body = hasBody ? await readBody(req) : undefined;

    const upstream = await fetch(target, {
      method: req.method,
      headers,
      body,
      redirect: 'follow',
      signal: AbortSignal.timeout(55_000), // stay under the 60s function limit
    });

    res.statusCode = upstream.status;
    upstream.headers.forEach((value, key) => {
      if (!SKIP_HEADERS.has(key.toLowerCase())) {
        res.setHeader(key, value);
      }
    });

    if (!upstream.body) {
      return res.end();
    }

    // Stream the backend response straight through to the client
    Readable.fromWeb(upstream.body)
      .on('error', () => res.end())
      .pipe(res);
  } catch (err) {
    const timedOut = err && (err.name === 'TimeoutError' || err.name === 'AbortError');
    res.statusCode = timedOut ? 504 : 502;
    res.setHeader('Content-Type', 'application/json');
    res.end(
      JSON.stringify({
        detail: timedOut
          ? 'The model backend timed out. It may be cold-starting (free Hugging Face Spaces sleep after inactivity) — try again in about a minute.'
          : `Cannot reach the model backend at ${BACKEND}. Check MODEL_API_URL and that the Space is running. (${err?.message || 'unknown error'})`,
      })
    );
  }
}
