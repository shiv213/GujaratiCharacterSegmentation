import { createApp } from "./app.ts";
import { makePool, migrate } from "./db.ts";

const pool = makePool();
const version = await migrate(pool);
const server = await createApp({ pool, exportToken: process.env.EXPORT_TOKEN });
const port = Number(process.env.PORT ?? 8080);
server.listen(port, "::", () => {
  console.log(`gujhw-collect listening on :${port} (schema v${version}, export ${process.env.EXPORT_TOKEN ? "enabled" : "disabled"})`);
});

const shutdown = () => {
  server.close(() => pool.end().finally(() => process.exit(0)));
  setTimeout(() => process.exit(0), 8000).unref();
};
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
