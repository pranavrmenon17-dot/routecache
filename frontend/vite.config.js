import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const backendResultsPath = path.resolve(__dirname, '../backend/results.json');

function backendResultsPlugin() {
  return {
    name: 'serve-backend-results',
    configureServer(server) {
      server.middlewares.use('/backend/results.json', (_req, res) => {
        if (!fs.existsSync(backendResultsPath)) {
          res.statusCode = 404;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: 'results.json not found' }));
          return;
        }
        res.statusCode = 200;
        res.setHeader('Content-Type', 'application/json');
        res.end(fs.readFileSync(backendResultsPath, 'utf-8'));
      });
    },
    closeBundle() {
      if (fs.existsSync(backendResultsPath)) {
        const outDir = path.resolve(__dirname, 'dist/backend');
        fs.mkdirSync(outDir, { recursive: true });
        fs.copyFileSync(backendResultsPath, path.join(outDir, 'results.json'));
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), backendResultsPlugin()],
});
