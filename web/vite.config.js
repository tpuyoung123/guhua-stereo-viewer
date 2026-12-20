import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SCENES_DIR = path.resolve(__dirname, "../outputs/scenes");
const MIME_TYPES = {
  ".json": "application/json; charset=utf-8",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".bin": "application/octet-stream",
};

function scanScenes() {
  const scenes = [];
  if (!fs.existsSync(SCENES_DIR)) return { scenes };
  for (const name of fs.readdirSync(SCENES_DIR).sort()) {
    const dir = path.join(SCENES_DIR, name);
    const manifestPath = path.join(dir, "manifest.json");
    try {
      if (!fs.statSync(dir).isDirectory() || !fs.existsSync(manifestPath)) continue;
      const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
      if ((manifest.version || 1) < 2 || !Array.isArray(manifest.zones)) continue;
      scenes.push({
        id: manifest.id || name,
        path: name,
        title: manifest.title || name,
        subtitle: manifest.subtitle || "",
        cover: `${name}/${manifest.overview?.image || "overview.jpg"}`,
        width: manifest.width,
        height: manifest.height,
        aspect: manifest.aspect,
        numLayers: manifest.numLayers,
      });
    } catch (err) {
      console.warn(`[scenes] 跳过不可用场景 ${name}: ${err.message}`);
    }
  }
  return { scenes };
}

function scenesMiddleware(req, res, next) {
  if (!req.url || !req.url.startsWith("/assets/scenes/")) return next();
  if (req.method !== "GET" && req.method !== "HEAD") return next();

  const rawPath = req.url.split("?")[0];
  let rel;
  try {
    rel = decodeURIComponent(rawPath.slice("/assets/scenes/".length));
  } catch {
    res.statusCode = 400;
    res.end("Bad request");
    return;
  }

  if (rel === "index.json") {
    res.setHeader("Content-Type", MIME_TYPES[".json"]);
    res.setHeader("Cache-Control", "no-store");
    res.end(JSON.stringify(scanScenes(), null, 2));
    return;
  }

  const filePath = path.resolve(SCENES_DIR, rel);
  if (filePath !== SCENES_DIR && !filePath.startsWith(SCENES_DIR + path.sep)) {
    res.statusCode = 403;
    res.end("Forbidden");
    return;
  }

  fs.stat(filePath, (err, stat) => {
    if (err || !stat.isFile()) {
      next();
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    res.setHeader("Content-Type", MIME_TYPES[ext] || "application/octet-stream");
    res.setHeader("Content-Length", stat.size);
    res.setHeader("Cache-Control", "no-cache");
    if (req.method === "HEAD") {
      res.end();
      return;
    }
    const stream = fs.createReadStream(filePath);
    stream.on("error", () => {
      if (!res.headersSent) res.statusCode = 500;
      res.end();
    });
    stream.pipe(res);
  });
}

function localScenesPlugin() {
  return {
    name: "local-scenes",
    configureServer(server) {
      server.middlewares.use(scenesMiddleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(scenesMiddleware);
    },
  };
}

export default defineConfig({
  plugins: [localScenesPlugin()],
  server: {
    port: 5173,
    host: "0.0.0.0",
  },
  preview: {
    port: 4173,
    host: "0.0.0.0",
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
