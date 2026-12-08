# Stage 1: pick the two onnxruntime-web runtime files served at /vendor/ort/ (the package itself is ~100 MB).
FROM node:24-alpine AS ort
WORKDIR /x
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund && mkdir -p /ort \
 && cp node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm /ort/ \
 && cp node_modules/onnxruntime-web/LICENSE /ort/LICENSE.txt 2>/dev/null || true

FROM node:24-alpine
ENV NODE_ENV=production NODE_NO_WARNINGS=1
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force
COPY charset.json ./
COPY src ./src
COPY public ./public
COPY --from=ort /ort ./public/vendor/ort
USER node
EXPOSE 8080
CMD ["node", "src/server.ts"]
