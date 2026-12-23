import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

/** Compute short content hashes for all files in public/data so updated models bust browser Cache API & CDN automatically. */
function computeDataVersions(): Record<string, string> {
  const dataDir = path.resolve(process.cwd(), "public", "data");
  const versions: Record<string, string> = {};
  try {
    for (const entry of fs.readdirSync(dataDir, { withFileTypes: true })) {
      if (!entry.isFile() || entry.name.startsWith(".")) continue;
      const full = path.join(dataDir, entry.name);
      const hash = crypto.createHash("sha256").update(fs.readFileSync(full)).digest("hex").slice(0, 10);
      versions[entry.name] = hash;
    }
  } catch {
    // public/data absent in minimal environments
  }
  return versions;
}

function htmlRoutingPlugin(): Plugin {
  const rootDir = process.cwd();
  const publicDir = path.resolve(rootDir, "public");
  const distDir = path.resolve(rootDir, "dist");
  const hillDir = path.resolve(rootDir, "out", "hill");

  const resolveFileUnder = (base: string, rel: string): string | null => {
    const resolved = path.resolve(base, rel);
    if (!resolved.startsWith(base + path.sep) && resolved !== base) return null;
    try {
      return fs.statSync(resolved).isFile() ? resolved : null;
    } catch {
      return null;
    }
  };
  const existsUnder = (base: string, rel: string): boolean => resolveFileUnder(base, rel) !== null;

  const attachMiddleware = (
    middlewares: { use: (fn: (req: any, res: any, next: () => void) => void) => void },
    isPreview: boolean,
  ) => {
    middlewares.use((req, res, next) => {
      if (req.method !== "GET" && req.method !== "HEAD") return next();
      const rawUrl = req.url ?? "/";
      const qIdx = rawUrl.indexOf("?");
      const rawPath = qIdx >= 0 ? rawUrl.slice(0, qIdx) : rawUrl;
      const query = qIdx >= 0 ? rawUrl.slice(qIdx) : "";

      let pathname = rawPath;
      try {
        pathname = decodeURIComponent(rawPath);
      } catch {
        return next();
      }

      // Map /plugin and /plugin/ cleanly to public/plugin/index.html instead of SPA fallback.
      if (pathname === "/plugin" || pathname === "/plugin/") {
        req.url = `/plugin/index.html${query}`;
        return next();
      }

      // Support directory URLs under out/hill/ (e.g. /bio2-listen, /bio2-listen/, /prosody-poc, /kokoro-ceiling)
      // when chimera-mux forwards non-file directory paths to Vite. Inject <base href="/<dir>/"> so relative
      // audio/wav assets resolve even when chimera-mux's urllib proxy serves /bio2-listen without a trailing slash.
      if (!isPreview && pathname !== "/" && !pathname.endsWith(".html")) {
        const dirRel = pathname.replace(/^\/+|\/+$/g, "");
        if (dirRel) {
          const hillHtml =
            resolveFileUnder(hillDir, path.join(dirRel, "index.html")) ??
            resolveFileUnder(hillDir, path.join(dirRel, "listen.html"));
          if (hillHtml) {
            let html = fs.readFileSync(hillHtml, "utf8");
            const safeDir = dirRel.replace(/["<>]/g, "");
            if (!/<base\b/i.test(html)) {
              const baseTag = `<base href="/${safeDir}/" />`;
              html = /<head[^>]*>/i.test(html)
                ? html.replace(/<head[^>]*>/i, (m) => `${m}\n${baseTag}`)
                : `${baseTag}\n${html}`;
            }
            const body = Buffer.from(html, "utf8");
            res.statusCode = 200;
            res.setHeader("Content-Type", "text/html; charset=utf-8");
            res.setHeader("Cache-Control", "no-cache");
            res.setHeader("Content-Length", String(body.length));
            res.end(req.method === "HEAD" ? undefined : body);
            return;
          }
        }
      }

      // Never silently rewrite missing *.html pages to the SPA index.html.
      if (pathname.endsWith(".html")) {
        const rel = pathname.replace(/^\/+/, "");
        const found = isPreview
          ? existsUnder(distDir, rel)
          : existsUnder(rootDir, rel) || existsUnder(publicDir, rel);
        if (!found) {
          const safePath = pathname.replace(/[<>&"]/g, (ch) =>
            ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;" })[ch] ?? ch,
          );
          res.statusCode = 404;
          res.setHeader("Content-Type", "text/html; charset=utf-8");
          res.end(
            `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>404 Not Found</title>` +
              `<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#07090d;color:#e4ebf5;font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace}` +
              `main{max-width:520px;padding:28px 32px;border:1px solid #1e2836;background:#0c1118;border-radius:6px}` +
              `h1{margin:0 0 8px;font-size:16px;color:#ff6b72}code{color:#8be9fd}a{color:#7ee787;text-decoration:none}a:hover{text-decoration:underline}</style></head>` +
              `<body><main><h1>404 · HTML Not Found</h1><p>Requested page <code>${safePath}</code> does not exist on disk.</p>` +
              `<p><a href="/">← Back to Universal Throat Studio</a></p></main></body></html>`,
          );
          return;
        }
      }

      next();
    });
  };

  return {
    name: "chimera-html-routing",
    configureServer(server) {
      attachMiddleware(server.middlewares, false);
    },
    configurePreviewServer(server) {
      attachMiddleware(server.middlewares, true);
    },
  };
}

export default defineConfig({
  base: process.env.VITE_BASE || "/",
  define: {
    __UT_DATA_VERSIONS__: JSON.stringify(computeDataVersions()),
  },
  plugins: [react(), htmlRoutingPlugin()],
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/three")) return "three";
          if (id.includes("node_modules/react") || id.includes("node_modules/zustand")) return "vendor";
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5317,
    strictPort: true,
    allowedHosts: true,
    proxy: {
      "/api/prosody-g384": {
        target: "http://127.0.0.1:8766",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/prosody-g384/, ""),
      },
      "/api/prosody-zh": {
        target: "http://127.0.0.1:8768",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/prosody-zh/, ""),
      },
      "/api/prosody-ja": {
        target: "http://127.0.0.1:8769",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/prosody-ja/, ""),
      },
      "/api/voice-clone": {
        target: "http://127.0.0.1:8767",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/voice-clone/, ""),
      },
      "/v1": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
      },
      "/api/health": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
        rewrite: () => "/health",
      },
      "/docs": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
      },
      "/openapi.json": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: "127.0.0.1",
    port: 5318,
    strictPort: true,
    allowedHosts: true,
    proxy: {
      "/api/prosody-g384": {
        target: "http://127.0.0.1:8766",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/prosody-g384/, ""),
      },
      "/api/prosody-zh": {
        target: "http://127.0.0.1:8768",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/prosody-zh/, ""),
      },
      "/api/prosody-ja": {
        target: "http://127.0.0.1:8769",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/prosody-ja/, ""),
      },
      "/api/voice-clone": {
        target: "http://127.0.0.1:8767",
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api\/voice-clone/, ""),
      },
      "/v1": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
      },
      "/api/health": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
        rewrite: () => "/health",
      },
      "/docs": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
      },
      "/openapi.json": {
        target: "http://127.0.0.1:8780",
        changeOrigin: true,
      },
    },
  },
});
