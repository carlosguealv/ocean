import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function localAssetsAndSavePlugin() {
  return {
    name: 'meow-test-server',
    configureServer(server) {
      server.middlewares.use('/cat.jpg', (req, res, next) => {
        if (req.method !== 'GET') return next();
        const filePath = path.join(__dirname, 'cat.jpg');
        if (!fs.existsSync(filePath)) return next();
        res.writeHead(200, { 'Content-Type': 'image/jpeg', 'Cache-Control': 'no-cache' });
        fs.createReadStream(filePath).pipe(res);
      });

      server.middlewares.use('/api/save', (req, res, next) => {
        if (req.method !== 'POST') return next();
        let body = '';
        req.on('data', (chunk) => (body += chunk));
        req.on('end', () => {
          try {
            const { name, rows } = JSON.parse(body);
            const cleanName =
              (name || 'anonymous')
                .trim()
                .replace(/[^a-zA-Z0-9_-]+/g, '_')
                .replace(/^_+|_+$/g, '') || 'anonymous';

            const responsesDir = path.join(__dirname, 'responses');
            if (!fs.existsSync(responsesDir)) fs.mkdirSync(responsesDir);

            let filename = `${cleanName}.csv`;
            let counter = 1;
            while (fs.existsSync(path.join(responsesDir, filename))) {
              filename = `${cleanName}-${counter}.csv`;
              counter++;
            }

            const escape = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
            const header = ['section', 'item_id', 'question', 'answer'];
            const lines = [header.join(',')];
            for (const row of rows) {
              lines.push(
                [row.section, row.item_id, row.question, row.answer]
                  .map(escape)
                  .join(',')
              );
            }
            fs.writeFileSync(
              path.join(responsesDir, filename),
              lines.join('\n') + '\n',
              'utf8'
            );

            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ ok: true, filename }));
          } catch (err) {
            res.writeHead(500, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ ok: false, error: String(err) }));
          }
        });
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), localAssetsAndSavePlugin()],
  server: {
    port: 5173,
    strictPort: false,
    open: true,
  },
});
